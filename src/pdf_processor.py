"""PDF text extraction (PyMuPDF) and text chunking (LangChain)."""

from pathlib import Path


def extract_text_from_pdf(pdf_path: Path) -> str:
    """Extract raw text from a PDF file using PyMuPDF."""
    raise NotImplementedError("PDF extraction will be implemented in an upcoming milestone.")


def split_text_into_chunks(text: str) -> list[str]:
    """Split extracted text into overlapping chunks for embedding and retrieval."""
    raise NotImplementedError("Text chunking will be implemented in an upcoming milestone.")
