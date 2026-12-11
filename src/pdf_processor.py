"""PDF text extraction (PyMuPDF) and text chunking utilities."""

from collections.abc import Sequence
from dataclasses import dataclass
import logging
import re
from pathlib import Path

import pymupdf

logger = logging.getLogger(__name__)

# Lightweight token-approximation defaults (~1 word/punctuation unit ≈ 1 token).
DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 50
_TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]")


class PDFExtractionError(Exception):
    """Raised when a PDF file is invalid, unreadable, or cannot be processed."""


@dataclass(frozen=True)
class PageText:
    """Extracted text content for a single PDF page."""

    page_number: int
    text: str


@dataclass(frozen=True)
class PDFExtractionResult:
    """Structured result returned after extracting text from a PDF."""

    filename: str
    total_pages: int
    pages: list[PageText]
    full_text: str
    non_empty_pages: int

    @property
    def has_text(self) -> bool:
        """Return True if at least one page contains extractable text."""
        return self.non_empty_pages > 0


@dataclass(frozen=True)
class TextChunk:
    """A single text chunk derived from one PDF page with source page metadata."""

    chunk_id: str
    text: str
    page_number: int


def _extract_from_document(doc: pymupdf.Document, filename: str) -> PDFExtractionResult:
    """Extract page-numbered text from an opened PyMuPDF document."""
    if doc.needs_pass:
        logger.warning("Rejected password-protected PDF: %s", filename)
        raise PDFExtractionError(
            "This PDF is password-protected. Please unlock it before uploading."
        )

    total_pages = doc.page_count
    if total_pages == 0:
        logger.warning("Rejected PDF with 0 pages: %s", filename)
        raise PDFExtractionError("The PDF contains no pages.")

    pages: list[PageText] = []
    formatted_sections: list[str] = []
    non_empty_pages = 0

    for page_index in range(total_pages):
        page_number = page_index + 1
        page = doc.load_page(page_index)
        raw_text = page.get_text("text")
        cleaned_text = raw_text.strip()

        if cleaned_text:
            non_empty_pages += 1
            section_body = cleaned_text
        else:
            logger.debug("No extractable text on page %d of %s", page_number, filename)
            section_body = "[No extractable text found on this page]"

        pages.append(PageText(page_number=page_number, text=cleaned_text))
        formatted_sections.append(f"--- Page {page_number} ---\n{section_body}")

    full_text = "\n\n".join(formatted_sections)
    logger.info(
        "Extracted text from '%s': %d total page(s), %d page(s) with text.",
        filename,
        total_pages,
        non_empty_pages,
    )

    return PDFExtractionResult(
        filename=filename,
        total_pages=total_pages,
        pages=pages,
        full_text=full_text,
        non_empty_pages=non_empty_pages,
    )


def extract_text_from_bytes(
    pdf_bytes: bytes, filename: str = "uploaded.pdf"
) -> PDFExtractionResult:
    """Extract text from raw PDF bytes using PyMuPDF, preserving page numbers."""
    if not filename.lower().endswith(".pdf"):
        logger.warning("Rejected non-PDF filename: %s", filename)
        raise PDFExtractionError("Invalid file type. Please upload a .pdf file.")

    if not pdf_bytes:
        logger.warning("Rejected empty file upload: %s", filename)
        raise PDFExtractionError("The uploaded file is empty.")

    logger.info("Starting PDF extraction for '%s' (%d bytes).", filename, len(pdf_bytes))

    try:
        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
            return _extract_from_document(doc, filename=filename)
    except PDFExtractionError:
        raise
    except Exception as exc:
        logger.exception("Failed to extract text from '%s'.", filename)
        raise PDFExtractionError(
            "Could not read the uploaded PDF. The file may be corrupted or not a valid PDF."
        ) from exc


def extract_text_from_pdf(pdf_path: Path) -> PDFExtractionResult:
    """Extract text from a PDF file path using PyMuPDF, preserving page numbers."""
    path = Path(pdf_path)
    if not path.is_file():
        logger.error("PDF file not found: %s", path)
        raise PDFExtractionError(f"File not found: {path}")

    return extract_text_from_bytes(path.read_bytes(), filename=path.name)


def _validate_chunk_params(chunk_size: int, chunk_overlap: int) -> None:
    """Validate chunking parameters before splitting text."""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if isinstance(chunk_overlap, bool) or not isinstance(chunk_overlap, int) or chunk_overlap < 0:
        raise ValueError("chunk_overlap must be a non-negative integer.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")


def _chunk_page_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split one page's text into overlapping token-approximated windows."""
    tokens = list(_TOKEN_PATTERN.finditer(text))
    if not tokens:
        return []

    total_tokens = len(tokens)
    step = chunk_size - chunk_overlap
    page_chunks: list[str] = []

    for start_idx in range(0, total_tokens, step):
        end_idx = min(start_idx + chunk_size, total_tokens)
        start_char = tokens[start_idx].start()
        end_char = tokens[end_idx - 1].end()
        chunk_text = text[start_char:end_char].strip()

        if chunk_text:
            page_chunks.append(chunk_text)

        if end_idx >= total_tokens:
            break

    return page_chunks


def split_text_into_chunks(
    extracted_data: PDFExtractionResult | Sequence[PageText],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[TextChunk]:
    """Split extracted PDF pages into overlapping chunks while preserving page numbers.

    Uses a lightweight regex token approximation (words and punctuation marks) so
    chunk_size (~500 tokens) and chunk_overlap (~50 tokens) work without requiring
    an external tokenizer dependency. Pages are chunked independently so a chunk
    never spans across different page numbers.
    """
    _validate_chunk_params(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    pages = (
        extracted_data.pages
        if isinstance(extracted_data, PDFExtractionResult)
        else extracted_data
    )

    chunks: list[TextChunk] = []
    per_page_counts: dict[int, int] = {}

    for page in pages:
        cleaned_page_text = page.text.strip()
        if not cleaned_page_text:
            continue

        page_segments = _chunk_page_text(
            cleaned_page_text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for segment in page_segments:
            per_page_counts[page.page_number] = per_page_counts.get(page.page_number, 0) + 1
            chunk_id = f"page-{page.page_number}-chunk-{per_page_counts[page.page_number]}"
            chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    text=segment,
                    page_number=page.page_number,
                )
            )

    logger.info(
        "Generated %d chunk(s) across %d page(s) (chunk_size=%d, chunk_overlap=%d).",
        len(chunks),
        len(pages),
        chunk_size,
        chunk_overlap,
    )
    return chunks
