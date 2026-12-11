"""PDF text extraction (PyMuPDF) and text chunking (LangChain)."""

from dataclasses import dataclass
import logging
from pathlib import Path

import pymupdf

logger = logging.getLogger(__name__)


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


def split_text_into_chunks(text: str) -> list[str]:
    """Split extracted text into overlapping chunks for embedding and retrieval."""
    raise NotImplementedError("Text chunking will be implemented in an upcoming milestone.")
