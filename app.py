"""Streamlit frontend entry point for PDF Q&A Copilot."""

import logging

import streamlit as st

from src.pdf_processor import (
    PDFExtractionError,
    PDFExtractionResult,
    extract_text_from_bytes,
)


def configure_logging() -> None:
    """Configure application logging once without duplicating handlers on reruns."""
    root_logger = logging.getLogger()
    if not root_logger.handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        )


def render_extraction_results(result: PDFExtractionResult) -> None:
    """Display page count metrics and an expandable preview of extracted text."""
    col1, col2 = st.columns(2)
    col1.metric("Total Pages", result.total_pages)
    col2.metric("Pages with Text", result.non_empty_pages)

    if not result.has_text:
        st.warning(
            "No extractable text was found in this PDF. "
            "It may contain only blank pages or scanned images."
        )
    else:
        st.success(f"Successfully extracted text from '{result.filename}'.")

    with st.expander("Preview Extracted Text", expanded=False):
        st.text_area(
            label="Extracted content (with page numbers)",
            value=result.full_text,
            height=400,
            disabled=True,
        )


def main() -> None:
    """Render the Streamlit UI for uploading PDFs and previewing extracted text."""
    configure_logging()
    logger = logging.getLogger(__name__)

    st.set_page_config(page_title="PDF Q&A Copilot", page_icon="📄", layout="centered")
    st.title("PDF Q&A Copilot")
    st.caption("Upload a PDF document to extract and preview its text page by page.")

    uploaded_file = st.file_uploader(
        "Upload a PDF file",
        type=["pdf"],
        help="Select a text-based PDF document.",
    )

    if uploaded_file is None:
        st.info("Upload a PDF above to get started.")
        return

    logger.info(
        "Received uploaded file '%s' (%d bytes).",
        uploaded_file.name,
        uploaded_file.size,
    )

    try:
        with st.spinner("Extracting text from PDF..."):
            result = extract_text_from_bytes(
                pdf_bytes=uploaded_file.getvalue(),
                filename=uploaded_file.name,
            )
    except PDFExtractionError as exc:
        logger.warning("Handled PDF error for '%s': %s", uploaded_file.name, exc)
        st.error(str(exc))
        return
    except Exception:
        logger.exception("Unexpected error while processing '%s'.", uploaded_file.name)
        st.error("An unexpected error occurred while processing the PDF.")
        return

    render_extraction_results(result)


if __name__ == "__main__":
    main()
