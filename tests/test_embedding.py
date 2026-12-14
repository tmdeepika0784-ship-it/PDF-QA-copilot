"""Unit tests for Milestone 3 Gemini embedding generation (mocked, no real API calls)."""

import os
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import src.embedding as embedding_module
from src.embedding import (
    APIError,
    EmbeddedChunk,
    EmbeddingError,
    generate_embeddings,
)
from src.pdf_processor import TextChunk


def _make_mock_client(vectors_per_call: list[list[list[float]]]) -> MagicMock:
    """Create a mock Gemini client returning specified vectors per embed_content call."""
    client = MagicMock()
    responses = [
        SimpleNamespace(
            embeddings=[SimpleNamespace(values=vec) for vec in batch_vectors]
        )
        for batch_vectors in vectors_per_call
    ]
    client.models.embed_content.side_effect = responses
    return client


class TestGenerateEmbeddings(unittest.TestCase):
    """Tests covering Gemini embedding generation, metadata preservation, and errors."""

    def test_successful_embedding_generation_and_metadata_preservation(self) -> None:
        chunks = [
            TextChunk(chunk_id="page-1-chunk-1", text="First chunk text.", page_number=1),
            TextChunk(chunk_id="page-2-chunk-1", text="Second chunk text.", page_number=2),
        ]
        mock_client = _make_mock_client(
            [[[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]]]
        )

        result = generate_embeddings(chunks, model="gemini-embedding-001", client=mock_client)

        self.assertEqual(len(result), 2)
        self.assertTrue(all(isinstance(item, EmbeddedChunk) for item in result))

        self.assertEqual(result[0].chunk_id, "page-1-chunk-1")
        self.assertEqual(result[0].page_number, 1)
        self.assertEqual(result[0].text, "First chunk text.")
        self.assertEqual(result[0].embedding, [0.1, 0.2, 0.3, 0.4])
        self.assertEqual(result[0].dimensions, 4)

        self.assertEqual(result[1].chunk_id, "page-2-chunk-1")
        self.assertEqual(result[1].page_number, 2)
        self.assertEqual(result[1].text, "Second chunk text.")
        self.assertEqual(result[1].embedding, [0.5, 0.6, 0.7, 0.8])
        self.assertEqual(result[1].dimensions, 4)

        mock_client.models.embed_content.assert_called_once()

    def test_deduplicates_identical_chunk_texts_and_batches_requests(self) -> None:
        chunks = [
            TextChunk(chunk_id="page-1-chunk-1", text="Repeated text", page_number=1),
            TextChunk(chunk_id="page-2-chunk-1", text="Unique text", page_number=2),
            TextChunk(chunk_id="page-3-chunk-1", text="Repeated text", page_number=3),
        ]
        # batch_size=1 -> 2 unique texts => 2 API calls instead of 3
        mock_client = _make_mock_client([[[0.11, 0.22]], [[0.33, 0.44]]])

        result = generate_embeddings(chunks, batch_size=1, client=mock_client)

        self.assertEqual(mock_client.models.embed_content.call_count, 2)
        self.assertEqual(len(result), 3)
        self.assertEqual(result[0].chunk_id, "page-1-chunk-1")
        self.assertEqual(result[0].page_number, 1)
        self.assertEqual(result[0].embedding, [0.11, 0.22])

        self.assertEqual(result[1].chunk_id, "page-2-chunk-1")
        self.assertEqual(result[1].page_number, 2)
        self.assertEqual(result[1].embedding, [0.33, 0.44])

        self.assertEqual(result[2].chunk_id, "page-3-chunk-1")
        self.assertEqual(result[2].page_number, 3)
        self.assertEqual(result[2].embedding, [0.11, 0.22])

    def test_empty_input_returns_empty_list_without_api_call(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(generate_embeddings([]), [])
            blank_chunks = [TextChunk(chunk_id="page-1-chunk-1", text="   \n", page_number=1)]
            self.assertEqual(generate_embeddings(blank_chunks), [])

    def test_missing_api_key_raises_embedding_error(self) -> None:
        chunks = [TextChunk(chunk_id="page-1-chunk-1", text="Hello", page_number=1)]
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(EmbeddingError) as ctx:
                generate_embeddings(chunks)
        self.assertIn("GEMINI_API_KEY", str(ctx.exception))

    def test_api_error_is_handled_gracefully(self) -> None:
        chunks = [TextChunk(chunk_id="page-1-chunk-1", text="Hello", page_number=1)]
        mock_client = MagicMock()
        mock_client.models.embed_content.side_effect = APIError(
            429,
            {
                "error": {
                    "code": 429,
                    "message": "rate limited",
                    "status": "RESOURCE_EXHAUSTED",
                }
            },
        )

        with self.assertRaises(EmbeddingError) as ctx:
            generate_embeddings(chunks, client=mock_client, max_retries=0)
        self.assertIn("rate limit", str(ctx.exception).lower())

    def test_api_error_logging_includes_details_and_redacts_secrets(self) -> None:
        chunks = [TextChunk(chunk_id="page-1-chunk-1", text="Hello", page_number=1)]
        mock_client = MagicMock()
        mock_client.models.embed_content.side_effect = APIError(
            429,
            {
                "error": {
                    "code": 429,
                    "message": "Quota exceeded for key=AIzaSyDummySecret123456",
                    "status": "RESOURCE_EXHAUSTED",
                    "details": [
                        {
                            "@type": "type.googleapis.com/google.rpc.ErrorInfo",
                            "reason": "RATE_LIMIT_EXCEEDED",
                        },
                        {
                            "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                            "violations": [
                                {
                                    "quotaMetric": "generativelanguage.googleapis.com/embed_content_requests",
                                    "quotaId": "EmbedContentRequestsPerMinutePerProjectPerModel",
                                }
                            ],
                        },
                    ],
                }
            },
        )

        with self.assertLogs("src.embedding", level="ERROR") as log_ctx:
            with self.assertRaises(EmbeddingError):
                generate_embeddings(chunks, client=mock_client, max_retries=0)

        logged_output = "\n".join(log_ctx.output)
        self.assertIn("code=429", logged_output)
        self.assertIn("status=RESOURCE_EXHAUSTED", logged_output)
        self.assertIn("RATE_LIMIT_EXCEEDED", logged_output)
        self.assertIn("EmbedContentRequestsPerMinutePerProjectPerModel", logged_output)
        self.assertNotIn("AIzaSyDummySecret123456", logged_output)

    def test_unexpected_exception_is_wrapped_in_embedding_error(self) -> None:
        chunks = [TextChunk(chunk_id="page-1-chunk-1", text="Hello", page_number=1)]
        mock_client = MagicMock()
        mock_client.models.embed_content.side_effect = RuntimeError("network timeout")

        with self.assertRaises(EmbeddingError):
            generate_embeddings(chunks, client=mock_client)

    def test_response_validation_catches_bad_counts_empty_vectors_and_mismatched_dims(self) -> None:
        chunks = [
            TextChunk(chunk_id="page-1-chunk-1", text="Text A", page_number=1),
            TextChunk(chunk_id="page-1-chunk-2", text="Text B", page_number=1),
        ]

        # 1. Wrong number of embeddings returned
        wrong_count_client = _make_mock_client([[[0.1, 0.2]]])
        with self.assertRaises(EmbeddingError):
            generate_embeddings(chunks, client=wrong_count_client)

        # 2. Empty vector returned
        empty_vec_client = _make_mock_client([[[0.1, 0.2], []]])
        with self.assertRaises(EmbeddingError):
            generate_embeddings(chunks, client=empty_vec_client)

        # 3. Mismatched dimensions within response
        mismatch_dim_client = _make_mock_client([[[0.1, 0.2], [0.3, 0.4, 0.5]]])
        with self.assertRaises(EmbeddingError):
            generate_embeddings(chunks, client=mismatch_dim_client)

    def test_client_created_with_api_key_when_not_injected(self) -> None:
        chunks = [TextChunk(chunk_id="page-1-chunk-1", text="Hello", page_number=1)]
        fake_client = _make_mock_client([[[0.25, 0.75]]])
        fake_genai = MagicMock()
        fake_genai.Client.return_value = fake_client

        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake-secret-key"}, clear=True):
            with patch.object(embedding_module, "genai", fake_genai):
                result = generate_embeddings(chunks)

        fake_genai.Client.assert_called_once_with(api_key="fake-secret-key")
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].dimensions, 2)

    def test_token_aware_batching_respects_max_tokens_per_batch(self) -> None:
        # Each chunk has ~15 estimated tokens (60 chars / 4 = 15)
        chunks = [
            TextChunk(chunk_id="page-1-chunk-1", text="a" * 60, page_number=1),
            TextChunk(chunk_id="page-1-chunk-2", text="b" * 60, page_number=1),
            TextChunk(chunk_id="page-2-chunk-1", text="c" * 60, page_number=2),
        ]
        mock_client = _make_mock_client([[[0.1, 0.2]], [[0.3, 0.4]], [[0.5, 0.6]]])

        result = generate_embeddings(
            chunks,
            batch_size=10,
            max_tokens_per_batch=20,
            client=mock_client,
        )

        self.assertEqual(mock_client.models.embed_content.call_count, 3)
        self.assertEqual([c.chunk_id for c in result], ["page-1-chunk-1", "page-1-chunk-2", "page-2-chunk-1"])
        self.assertEqual([c.page_number for c in result], [1, 1, 2])

    @patch("src.embedding.time.sleep")
    @patch("src.embedding.time.monotonic")
    def test_tpm_pacing_waits_when_next_batch_exceeds_minute_budget(
        self, mock_monotonic: MagicMock, mock_sleep: MagicMock
    ) -> None:
        chunks = [
            TextChunk(chunk_id="page-1-chunk-1", text="x" * 80, page_number=1),
            TextChunk(chunk_id="page-2-chunk-1", text="y" * 80, page_number=2),
        ]
        # Each chunk estimates 20 tokens; budget=25 -> batch 2 must wait 60s window expiry
        mock_monotonic.side_effect = [100.0, 101.0, 161.0, 161.0]
        mock_client = _make_mock_client([[[0.1, 0.2]], [[0.3, 0.4]]])

        result = generate_embeddings(
            chunks,
            batch_size=1,
            max_tokens_per_batch=25,
            max_tokens_per_minute=25,
            client=mock_client,
        )

        self.assertEqual(len(result), 2)
        mock_sleep.assert_called_once()
        self.assertGreaterEqual(mock_sleep.call_args[0][0], 59.0)

    @patch("src.embedding.time.sleep")
    def test_retry_respects_google_retry_delay_and_retries_only_failed_batch(
        self, mock_sleep: MagicMock
    ) -> None:
        chunks = [
            TextChunk(chunk_id="page-1-chunk-1", text="Batch 1 text", page_number=1),
            TextChunk(chunk_id="page-2-chunk-1", text="Batch 2 text", page_number=2),
        ]
        batch1_ok = SimpleNamespace(embeddings=[SimpleNamespace(values=[0.1, 0.2, 0.3])])
        batch2_ok = SimpleNamespace(embeddings=[SimpleNamespace(values=[0.4, 0.5, 0.6])])
        rate_limit_err = APIError(
            429,
            {
                "error": {
                    "code": 429,
                    "message": "Quota exceeded for EmbedContentTokensPerMinutePerProjectPerModel-FreeTier.",
                    "status": "RESOURCE_EXHAUSTED",
                    "details": [
                        {
                            "@type": "type.googleapis.com/google.rpc.RetryInfo",
                            "retryDelay": "58s",
                        }
                    ],
                }
            },
        )
        mock_client = MagicMock()
        mock_client.models.embed_content.side_effect = [batch1_ok, rate_limit_err, batch2_ok]

        progress_updates: list[str] = []
        result = generate_embeddings(
            chunks,
            batch_size=1,
            max_retries=2,
            client=mock_client,
            progress_callback=lambda p: progress_updates.append(p.message),
        )

        # Call 1 = Batch 1 (ok), Call 2 = Batch 2 (429), Call 3 = Batch 2 retry (ok)
        self.assertEqual(mock_client.models.embed_content.call_count, 3)
        calls = mock_client.models.embed_content.call_args_list
        self.assertEqual(calls[0].kwargs["contents"], ["Batch 1 text"])
        self.assertEqual(calls[1].kwargs["contents"], ["Batch 2 text"])
        self.assertEqual(calls[2].kwargs["contents"], ["Batch 2 text"])

        mock_sleep.assert_called_once_with(58.0)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0].embedding, [0.1, 0.2, 0.3])
        self.assertEqual(result[1].embedding, [0.4, 0.5, 0.6])
        self.assertTrue(any("58s" in msg for msg in progress_updates))

    @patch("src.embedding.time.sleep")
    def test_partial_failure_preserves_cache_and_recovers_without_reembedding_successes(
        self, mock_sleep: MagicMock
    ) -> None:
        chunks = [
            TextChunk(chunk_id="page-1-chunk-1", text="Chunk one", page_number=1),
            TextChunk(chunk_id="page-2-chunk-1", text="Chunk two", page_number=2),
        ]
        batch1_ok = SimpleNamespace(embeddings=[SimpleNamespace(values=[0.1, 0.2])])
        batch2_ok = SimpleNamespace(embeddings=[SimpleNamespace(values=[0.3, 0.4])])
        quota_err = APIError(
            429,
            {
                "error": {
                    "code": 429,
                    "message": "Quota exceeded. Please retry in 58s.",
                    "status": "RESOURCE_EXHAUSTED",
                }
            },
        )

        # First run: Batch 1 succeeds, Batch 2 fails even after 1 retry
        first_client = MagicMock()
        first_client.models.embed_content.side_effect = [batch1_ok, quota_err, quota_err]
        vector_cache: dict[str, list[float]] = {}

        with self.assertRaises(EmbeddingError) as ctx:
            generate_embeddings(
                chunks,
                batch_size=1,
                max_retries=1,
                cached_vectors=vector_cache,
                client=first_client,
            )

        self.assertIn("58s", str(ctx.exception))
        self.assertEqual(vector_cache, {"Chunk one": [0.1, 0.2]})
        self.assertEqual(ctx.exception.partial_vectors, {"Chunk one": [0.1, 0.2]})
        mock_sleep.assert_called_once_with(58.0)

        # Recovery run: only Chunk two should be sent to the API
        recovery_client = MagicMock()
        recovery_client.models.embed_content.side_effect = [batch2_ok]

        recovered = generate_embeddings(
            chunks,
            batch_size=1,
            cached_vectors=vector_cache,
            client=recovery_client,
        )

        recovery_client.models.embed_content.assert_called_once()
        self.assertEqual(
            recovery_client.models.embed_content.call_args.kwargs["contents"],
            ["Chunk two"],
        )
        self.assertEqual(len(recovered), 2)
        self.assertEqual(recovered[0].chunk_id, "page-1-chunk-1")
        self.assertEqual(recovered[0].page_number, 1)
        self.assertEqual(recovered[0].embedding, [0.1, 0.2])
        self.assertEqual(recovered[1].chunk_id, "page-2-chunk-1")
        self.assertEqual(recovered[1].page_number, 2)
        self.assertEqual(recovered[1].embedding, [0.3, 0.4])
        self.assertEqual(recovered[0].dimensions, 2)


if __name__ == "__main__":
    unittest.main()
