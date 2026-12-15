"""Text embedding generation using Google's Gemini embedding API."""

from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import json
import logging
import re
import time
from typing import Any

from src.config import EMBEDDING_MODEL, get_gemini_api_key
from src.pdf_processor import TextChunk

try:
    from google import genai
    from google.genai import types
    from google.genai.errors import APIError
except ImportError:  # Allows mocked tests & app startup before google-genai is installed
    genai = None  # type: ignore[assignment]
    types = None  # type: ignore[assignment]

    class APIError(Exception):
        """Fallback APIError when google-genai is not installed."""


logger = logging.getLogger(__name__)

# Free Tier defaults: Gemini Embedding 1 allows 30,000 TPM; keep safe margins.
DEFAULT_BATCH_SIZE = 10
DEFAULT_MAX_TOKENS_PER_BATCH = 10_000
DEFAULT_MAX_TOKENS_PER_MINUTE = 24_000
DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_BACKOFF_SECONDS = 5.0
TPM_WINDOW_SECONDS = 60.0
DEFAULT_TASK_TYPE = "RETRIEVAL_DOCUMENT"
QUERY_TASK_TYPE = "RETRIEVAL_QUERY"

_TOKEN_ESTIMATE_PATTERN = re.compile(r"\w+|[^\w\s]")
_RETRY_MESSAGE_PATTERN = re.compile(r"retry\s+in\s+(\d+(?:\.\d+)?)\s*s", re.IGNORECASE)
_DURATION_MINUTES_SECONDS_PATTERN = re.compile(
    r"^(?:(\d+)m)?\s*(?:(\d+(?:\.\d+)?)s)?$", re.IGNORECASE
)


class EmbeddingError(Exception):
    """Raised when Gemini embedding configuration, request, or response fails."""

    def __init__(
        self,
        message: str,
        partial_vectors: dict[str, list[float]] | None = None,
    ) -> None:
        super().__init__(message)
        self.partial_vectors: dict[str, list[float]] = partial_vectors or {}


@dataclass(frozen=True)
class EmbeddedChunk:
    """A text chunk paired with its generated embedding vector and metadata."""

    chunk_id: str
    text: str
    page_number: int
    embedding: list[float]

    @property
    def dimensions(self) -> int:
        """Return the number of dimensions in the embedding vector."""
        return len(self.embedding)


@dataclass(frozen=True)
class EmbeddingProgress:
    """Progress snapshot emitted while batching and retrying embeddings."""

    completed_batches: int
    total_batches: int
    completed_unique_texts: int
    total_unique_texts: int
    message: str


def estimate_tokens(text: str) -> int:
    """Conservatively estimate token count to avoid exceeding Gemini TPM limits."""
    if not text:
        return 0
    regex_count = len(_TOKEN_ESTIMATE_PATTERN.findall(text))
    char_estimate = (len(text) + 3) // 4
    return max(1, regex_count, char_estimate)


def _create_gemini_client(api_key: str | None = None) -> Any:
    """Initialize a Gemini API client using an explicit or environment API key."""
    resolved_key = (api_key if api_key is not None else get_gemini_api_key()).strip()
    if not resolved_key:
        logger.warning("Gemini API key is missing from environment configuration.")
        raise EmbeddingError(
            "Missing Gemini API key. Add GEMINI_API_KEY to your .env file."
        )

    if genai is None:
        logger.error("google-genai package is not installed.")
        raise EmbeddingError(
            "The 'google-genai' package is not installed. Run: pip install -r requirements.txt"
        )

    return genai.Client(api_key=resolved_key)


def _build_embed_config(
    output_dimensionality: int | None,
    task_type: str = DEFAULT_TASK_TYPE,
) -> Any:
    """Create the EmbedContentConfig payload for Gemini embedding calls."""
    config_kwargs: dict[str, Any] = {"task_type": task_type}
    if output_dimensionality is not None:
        config_kwargs["output_dimensionality"] = output_dimensionality

    if types is not None:
        return types.EmbedContentConfig(**config_kwargs)
    return config_kwargs


def _extract_vectors_from_response(
    response: Any, expected_count: int
) -> list[list[float]]:
    """Validate the Gemini API response and extract float vectors."""
    raw_embeddings = getattr(response, "embeddings", None)
    if raw_embeddings is None:
        raise EmbeddingError("Gemini API returned an invalid response without embeddings.")

    embeddings_list = list(raw_embeddings)
    if len(embeddings_list) != expected_count:
        raise EmbeddingError(
            f"Expected {expected_count} embedding(s) from Gemini API, "
            f"but received {len(embeddings_list)}."
        )

    vectors: list[list[float]] = []
    for index, item in enumerate(embeddings_list):
        values = getattr(item, "values", None)
        if not values:
            raise EmbeddingError(
                f"Gemini API returned an empty embedding vector at index {index}."
            )
        try:
            vector = [float(value) for value in values]
        except (TypeError, ValueError) as exc:
            raise EmbeddingError(
                f"Gemini API returned non-numeric embedding values at index {index}."
            ) from exc
        vectors.append(vector)

    dimensions = {len(vector) for vector in vectors}
    if len(dimensions) != 1:
        raise EmbeddingError(
            "Gemini API returned embeddings with inconsistent vector dimensions."
        )

    return vectors


_API_KEY_PATTERN = re.compile(r"AIza[0-9A-Za-z_-]{10,}")
_KEY_PARAM_PATTERN = re.compile(r"(?i)(api[_-]?key\s*[:=]\s*|key=)[^\s&\"']+")


def _redact_sensitive_text(text: str) -> str:
    """Redact potential API key values before writing error details to logs."""
    sanitized = _API_KEY_PATTERN.sub("[REDACTED_API_KEY]", text)
    return _KEY_PARAM_PATTERN.sub(r"\1[REDACTED]", sanitized)


def _extract_error_reasons(details: Any) -> list[str]:
    """Extract structured Google RPC error reasons or quota violation hints."""
    if not isinstance(details, dict):
        return []

    error_obj = details.get("error", details)
    if not isinstance(error_obj, dict):
        return []

    reasons: list[str] = []
    if error_obj.get("reason"):
        reasons.append(str(error_obj["reason"]))

    nested_details = error_obj.get("details")
    if isinstance(nested_details, list):
        for entry in nested_details:
            if not isinstance(entry, dict):
                continue
            if entry.get("reason"):
                reasons.append(str(entry["reason"]))
            violations = entry.get("violations")
            if isinstance(violations, list):
                for violation in violations:
                    if isinstance(violation, dict):
                        metric = violation.get("quotaMetric")
                        quota_id = violation.get("quotaId")
                        desc = violation.get("description")
                        parts = [str(p) for p in (quota_id, metric, desc) if p]
                        if parts:
                            reasons.append(" | ".join(parts))

    return list(dict.fromkeys(reasons))


def _parse_duration_seconds(raw_value: Any) -> float | None:
    """Parse Google RetryInfo duration values like '58s', '1m5s', or {'seconds': 58}."""
    if isinstance(raw_value, (int, float)) and not isinstance(raw_value, bool):
        return float(raw_value) if raw_value > 0 else None

    if isinstance(raw_value, dict):
        seconds = raw_value.get("seconds", 0) or 0
        nanos = raw_value.get("nanos", 0) or 0
        total = float(seconds) + float(nanos) / 1_000_000_000.0
        return total if total > 0 else None

    if isinstance(raw_value, str):
        stripped = raw_value.strip()
        if not stripped:
            return None
        match = _DURATION_MINUTES_SECONDS_PATTERN.match(stripped)
        if match and (match.group(1) or match.group(2)):
            minutes = float(match.group(1) or 0.0)
            seconds = float(match.group(2) or 0.0)
            total = minutes * 60.0 + seconds
            return total if total > 0 else None

    return None


def _extract_retry_delay_seconds(exc: APIError) -> float | None:
    """Extract retryDelay in seconds from Gemini APIError details, headers, or message."""
    details = getattr(exc, "details", None)
    if isinstance(details, dict):
        error_obj = details.get("error", details)
        if isinstance(error_obj, dict):
            if "retryDelay" in error_obj:
                parsed = _parse_duration_seconds(error_obj["retryDelay"])
                if parsed is not None:
                    return parsed
            nested_details = error_obj.get("details")
            if isinstance(nested_details, list):
                for entry in nested_details:
                    if isinstance(entry, dict) and "retryDelay" in entry:
                        parsed = _parse_duration_seconds(entry["retryDelay"])
                        if parsed is not None:
                            return parsed

    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) if response is not None else None
    if headers is not None and hasattr(headers, "get"):
        retry_after = headers.get("Retry-After") or headers.get("retry-after")
        if retry_after is not None:
            try:
                parsed_header = float(str(retry_after).strip())
                if parsed_header > 0:
                    return parsed_header
            except ValueError:
                pass

    message = getattr(exc, "message", None)
    if isinstance(message, str):
        match = _RETRY_MESSAGE_PATTERN.search(message)
        if match:
            parsed_msg = float(match.group(1))
            if parsed_msg > 0:
                return parsed_msg

    return None


def _is_retryable_api_error(exc: APIError) -> bool:
    """Return True when the Gemini APIError indicates a transient rate/quota limit."""
    code = getattr(exc, "code", None)
    status = str(getattr(exc, "status", "") or "").upper()
    return code == 429 or status == "RESOURCE_EXHAUSTED"


def _safe_serialize_error_body(exc: APIError) -> str:
    """Safely serialize exc.details or fallback response body without request secrets."""
    details = getattr(exc, "details", None)
    if details not in (None, {}):
        if isinstance(details, (dict, list)):
            raw = json.dumps(details, ensure_ascii=False, default=str)
        else:
            raw = str(details)
        return _redact_sensitive_text(raw)

    response = getattr(exc, "response", None)
    if response is not None:
        response_text = getattr(response, "text", None)
        if response_text:
            return _redact_sensitive_text(str(response_text))

    return _redact_sensitive_text(str(exc))


def _log_api_error(exc: APIError) -> None:
    """Log full safe Gemini APIError context including status, reasons, and body."""
    code = getattr(exc, "code", None) or "unknown"
    status = getattr(exc, "status", None) or "unknown"
    message = getattr(exc, "message", None)
    safe_message = _redact_sensitive_text(str(message)) if message else "unavailable"
    details = getattr(exc, "details", None)
    reasons = _extract_error_reasons(details)
    safe_reasons = (
        _redact_sensitive_text(", ".join(reasons)) if reasons else "unspecified"
    )
    safe_body = _safe_serialize_error_body(exc)

    logger.error(
        "Gemini API error during embedding generation | code=%s | status=%s | "
        "reasons=%s | message=%s | body=%s",
        code,
        status,
        safe_reasons,
        safe_message,
        safe_body,
    )


def _format_api_error_message(exc: APIError) -> str:
    """Create a user-friendly error message without exposing sensitive details."""
    status_code = getattr(exc, "code", None)
    if status_code == 429:
        retry_delay = _extract_retry_delay_seconds(exc)
        if retry_delay is not None:
            return (
                "Gemini API rate/token quota exceeded. "
                f"Please retry after ~{int(round(retry_delay))}s or check your Gemini quota."
            )
        return "Gemini API rate limit exceeded. Please wait a moment and try again."
    if status_code in (401, 403):
        return "Gemini API authentication failed. Please verify GEMINI_API_KEY in .env."
    return "Gemini API request failed while generating embeddings. Check logs for details."


def _build_token_aware_batches(
    texts: list[str],
    batch_size: int,
    max_tokens_per_batch: int,
) -> list[tuple[list[str], int]]:
    """Group texts into batches bounded by both item count and token budget."""
    batches: list[tuple[list[str], int]] = []
    current_batch: list[str] = []
    current_tokens = 0

    for text in texts:
        text_tokens = estimate_tokens(text)
        exceeds_count = len(current_batch) >= batch_size
        exceeds_tokens = (
            bool(current_batch) and (current_tokens + text_tokens > max_tokens_per_batch)
        )
        if exceeds_count or exceeds_tokens:
            batches.append((current_batch, current_tokens))
            current_batch = []
            current_tokens = 0

        current_batch.append(text)
        current_tokens += text_tokens

    if current_batch:
        batches.append((current_batch, current_tokens))

    return batches


def _prune_tpm_window(window: deque[tuple[float, int]], now: float) -> int:
    """Drop usage entries older than 60s and return tokens used in the active window."""
    while window and (now - window[0][0]) >= TPM_WINDOW_SECONDS:
        window.popleft()
    return sum(tokens for _, tokens in window)


def _wait_for_tpm_budget(
    window: deque[tuple[float, int]],
    next_batch_tokens: int,
    max_tokens_per_minute: int,
    emit_progress: Callable[[str], None] | None = None,
) -> None:
    """Pause if sending the next batch would exceed the per-minute token safety margin."""
    while window:
        now = time.monotonic()
        used_tokens = _prune_tpm_window(window, now)
        if used_tokens + next_batch_tokens <= max_tokens_per_minute:
            return

        oldest_timestamp = window[0][0]
        wait_seconds = max(0.1, (oldest_timestamp + TPM_WINDOW_SECONDS) - now + 0.1)
        logger.info(
            "Pausing %.1fs to stay within safe Gemini TPM budget (%d + %d > %d).",
            wait_seconds,
            used_tokens,
            next_batch_tokens,
            max_tokens_per_minute,
        )
        if emit_progress is not None:
            emit_progress(
                f"Pausing {int(round(wait_seconds))}s to respect Gemini Free Tier "
                "30,000 tokens/minute limit..."
            )
        time.sleep(wait_seconds)


def _embed_single_batch_with_retries(
    active_client: Any,
    model: str,
    batch_texts: list[str],
    embed_config: Any,
    max_retries: int,
    partial_vectors: dict[str, list[float]],
    emit_progress: Callable[[str], None] | None = None,
) -> list[list[float]]:
    """Embed one batch, retrying only this batch on 429/RESOURCE_EXHAUSTED errors."""
    for attempt in range(max_retries + 1):
        try:
            response = active_client.models.embed_content(
                model=model,
                contents=batch_texts,
                config=embed_config,
            )
            return _extract_vectors_from_response(
                response, expected_count=len(batch_texts)
            )
        except EmbeddingError as exc:
            raise EmbeddingError(str(exc), partial_vectors=dict(partial_vectors)) from exc
        except APIError as exc:
            _log_api_error(exc)
            if _is_retryable_api_error(exc) and attempt < max_retries:
                parsed_delay = _extract_retry_delay_seconds(exc)
                delay_seconds = (
                    parsed_delay
                    if parsed_delay is not None
                    else DEFAULT_RETRY_BACKOFF_SECONDS * (2**attempt)
                )
                logger.warning(
                    "Rate limit hit on batch; retrying in %.1fs (attempt %d/%d).",
                    delay_seconds,
                    attempt + 1,
                    max_retries,
                )
                if emit_progress is not None:
                    emit_progress(
                        f"Rate limit hit. Waiting {int(round(delay_seconds))}s "
                        f"before retrying batch (attempt {attempt + 1}/{max_retries})..."
                    )
                time.sleep(delay_seconds)
                continue

            raise EmbeddingError(
                _format_api_error_message(exc),
                partial_vectors=dict(partial_vectors),
            ) from exc
        except Exception as exc:
            logger.exception("Unexpected error while generating Gemini embeddings.")
            raise EmbeddingError(
                "Failed to generate embeddings due to an unexpected error.",
                partial_vectors=dict(partial_vectors),
            ) from exc

    raise EmbeddingError(
        "Gemini API rate limit exceeded after retries.",
        partial_vectors=dict(partial_vectors),
    )


def _validate_positive_int(value: int, name: str) -> None:
    """Validate positive integer parameters, rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")


def generate_embeddings(
    chunks: Sequence[TextChunk],
    model: str = EMBEDDING_MODEL,
    batch_size: int = DEFAULT_BATCH_SIZE,
    output_dimensionality: int | None = None,
    api_key: str | None = None,
    client: Any | None = None,
    *,
    max_tokens_per_batch: int = DEFAULT_MAX_TOKENS_PER_BATCH,
    max_tokens_per_minute: int = DEFAULT_MAX_TOKENS_PER_MINUTE,
    max_retries: int = DEFAULT_MAX_RETRIES,
    cached_vectors: dict[str, list[float]] | None = None,
    progress_callback: Callable[[EmbeddingProgress], None] | None = None,
) -> list[EmbeddedChunk]:
    """Generate Gemini embeddings in token-safe batches while preserving chunk metadata."""
    _validate_positive_int(batch_size, "batch_size")
    _validate_positive_int(max_tokens_per_batch, "max_tokens_per_batch")
    _validate_positive_int(max_tokens_per_minute, "max_tokens_per_minute")
    if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
        raise ValueError("max_retries must be a non-negative integer.")
    if output_dimensionality is not None:
        _validate_positive_int(output_dimensionality, "output_dimensionality")

    if not chunks:
        logger.info("No chunks provided; skipping embedding generation.")
        return []

    valid_chunks = [chunk for chunk in chunks if chunk.text and chunk.text.strip()]
    if not valid_chunks:
        logger.info("All provided chunks were empty; skipping embedding generation.")
        return []

    # Deduplicate identical chunk texts and reuse any cached embeddings.
    unique_texts = list(dict.fromkeys(chunk.text for chunk in valid_chunks))
    text_to_vector: dict[str, list[float]] = {}
    expected_dim: int | None = None

    if cached_vectors:
        for text in unique_texts:
            if text in cached_vectors and cached_vectors[text]:
                vector = [float(v) for v in cached_vectors[text]]
                text_to_vector[text] = vector
                if expected_dim is None:
                    expected_dim = len(vector)

    pending_texts = [text for text in unique_texts if text not in text_to_vector]

    if pending_texts:
        active_client = (
            client if client is not None else _create_gemini_client(api_key=api_key)
        )
        embed_config = _build_embed_config(output_dimensionality=output_dimensionality)
        batches = _build_token_aware_batches(
            pending_texts,
            batch_size=batch_size,
            max_tokens_per_batch=max_tokens_per_batch,
        )
        total_batches = len(batches)
        tpm_window: deque[tuple[float, int]] = deque()

        logger.info(
            "Generating embeddings for %d chunk(s) (%d pending unique, %d batch(es)) "
            "using model '%s'.",
            len(valid_chunks),
            len(pending_texts),
            total_batches,
            model,
        )

        for batch_index, (batch_texts, batch_tokens) in enumerate(batches, start=1):
            def emit_status(status_msg: str) -> None:
                if progress_callback is not None:
                    progress_callback(
                        EmbeddingProgress(
                            completed_batches=batch_index - 1,
                            total_batches=total_batches,
                            completed_unique_texts=len(text_to_vector),
                            total_unique_texts=len(unique_texts),
                            message=status_msg,
                        )
                    )

            _wait_for_tpm_budget(
                window=tpm_window,
                next_batch_tokens=batch_tokens,
                max_tokens_per_minute=max_tokens_per_minute,
                emit_progress=emit_status,
            )

            emit_status(
                f"Embedding batch {batch_index}/{total_batches} "
                f"(~{batch_tokens} tokens)..."
            )

            batch_vectors = _embed_single_batch_with_retries(
                active_client=active_client,
                model=model,
                batch_texts=batch_texts,
                embed_config=embed_config,
                max_retries=max_retries,
                partial_vectors=text_to_vector,
                emit_progress=emit_status,
            )

            tpm_window.append((time.monotonic(), batch_tokens))

            batch_dim = len(batch_vectors[0])
            if expected_dim is None:
                expected_dim = batch_dim
            elif batch_dim != expected_dim:
                raise EmbeddingError(
                    "Gemini API returned inconsistent dimensions across embedding batches.",
                    partial_vectors=dict(text_to_vector),
                )

            for text, vector in zip(batch_texts, batch_vectors):
                text_to_vector[text] = vector
                if cached_vectors is not None:
                    cached_vectors[text] = list(vector)

            if progress_callback is not None:
                progress_callback(
                    EmbeddingProgress(
                        completed_batches=batch_index,
                        total_batches=total_batches,
                        completed_unique_texts=len(text_to_vector),
                        total_unique_texts=len(unique_texts),
                        message=f"Completed batch {batch_index}/{total_batches}.",
                    )
                )

    embedded_chunks = [
        EmbeddedChunk(
            chunk_id=chunk.chunk_id,
            text=chunk.text,
            page_number=chunk.page_number,
            embedding=list(text_to_vector[chunk.text]),
        )
        for chunk in valid_chunks
    ]

    logger.info(
        "Generated %d embedding(s) with %d dimension(s).",
        len(embedded_chunks),
        expected_dim or 0,
    )
    return embedded_chunks


def generate_query_embedding(
    query: str,
    model: str = EMBEDDING_MODEL,
    output_dimensionality: int | None = None,
    api_key: str | None = None,
    client: Any | None = None,
) -> list[float]:
    """Generate a Gemini embedding vector for a user question using RETRIEVAL_QUERY."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string.")
    if output_dimensionality is not None:
        _validate_positive_int(output_dimensionality, "output_dimensionality")

    cleaned_query = query.strip()
    active_client = client if client is not None else _create_gemini_client(api_key=api_key)
    embed_config = _build_embed_config(
        output_dimensionality=output_dimensionality,
        task_type=QUERY_TASK_TYPE,
    )

    logger.info(
        "Generating query embedding (%d chars) using model '%s' and task_type='%s'.",
        len(cleaned_query),
        model,
        QUERY_TASK_TYPE,
    )

    try:
        response = active_client.models.embed_content(
            model=model,
            contents=cleaned_query,
            config=embed_config,
        )
        vectors = _extract_vectors_from_response(response, expected_count=1)
        return vectors[0]
    except EmbeddingError:
        raise
    except APIError as exc:
        _log_api_error(exc)
        raise EmbeddingError(_format_api_error_message(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected error while generating Gemini query embedding.")
        raise EmbeddingError(
            "Failed to generate query embedding due to an unexpected error."
        ) from exc
