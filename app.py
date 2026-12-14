"""Streamlit frontend entry point for PDF Q&A Copilot."""

import hashlib
import logging

import streamlit as st

from src.embedding import (
    EmbeddedChunk,
    EmbeddingError,
    EmbeddingProgress,
    generate_embeddings,
)
from src.pdf_processor import (
    PDFExtractionError,
    PDFExtractionResult,
    TextChunk,
    extract_text_from_bytes,
    split_text_into_chunks,
)
from src.vector_store import (
    VectorStoreError,
    VectorStoreSummary,
    get_collection_info,
    store_embedded_chunks,
)

SAMPLE_CHUNK_PREVIEW_LIMIT = 5
EMBEDDING_PREVIEW_VALUES_LIMIT = 8


def configure_logging() -> None:
    """Configure application logging once without duplicating handlers on reruns."""
    root_logger = logging.getLogger()
    if not root_logger.handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        )


def render_extraction_results(
    result: PDFExtractionResult,
    chunks: list[TextChunk],
    embedded_chunks: list[EmbeddedChunk],
    embedding_error: str | None = None,
    vector_summary: VectorStoreSummary | None = None,
    vector_error: str | None = None,
) -> None:
    """Display page metrics, extracted text, chunks, embeddings, and DB storage status."""
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Pages", result.total_pages)
    col2.metric("Pages with Text", result.non_empty_pages)
    col3.metric("Total Chunks", len(chunks))

    emb_col1, emb_col2 = st.columns(2)
    emb_col1.metric("Total Embeddings", len(embedded_chunks))
    emb_col2.metric(
        "Embedding Dimensions",
        embedded_chunks[0].dimensions if embedded_chunks else 0,
    )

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

    if chunks:
        sample_chunks = chunks[:SAMPLE_CHUNK_PREVIEW_LIMIT]
        with st.expander(
            f"Preview Sample Chunks ({len(sample_chunks)} of {len(chunks)})",
            expanded=True,
        ):
            for chunk in sample_chunks:
                st.markdown(
                    f"**Chunk ID:** `{chunk.chunk_id}` | **Page:** {chunk.page_number}"
                )
                st.text_area(
                    label=f"Content for {chunk.chunk_id}",
                    value=chunk.text,
                    height=140,
                    disabled=True,
                    label_visibility="collapsed",
                    key=f"chunk_preview_{chunk.chunk_id}",
                )

    if embedding_error:
        st.warning(embedding_error)
        if chunks and len(embedded_chunks) < len(chunks):
            st.info(
                f"Cached {len(embedded_chunks)} of {len(chunks)} chunk embedding(s) so far. "
                "You can retry only the remaining chunks without re-embedding completed ones."
            )
            st.button("Retry Remaining Embeddings", key="retry_embeddings_btn")
    elif embedded_chunks:
        sample = embedded_chunks[0]
        preview_values = [
            round(value, 6)
            for value in sample.embedding[:EMBEDDING_PREVIEW_VALUES_LIMIT]
        ]
        with st.expander("Preview Embedding Vector (Sample)", expanded=True):
            st.markdown(
                f"**Chunk ID:** `{sample.chunk_id}` | "
                f"**Page:** {sample.page_number} | "
                f"**Dimensions:** {sample.dimensions}"
            )
            st.code(
                f"First {len(preview_values)} values of {sample.dimensions}: {preview_values}",
                language="python",
            )

    if vector_error:
        st.error(vector_error)
    elif vector_summary is not None and vector_summary.stored_count > 0:
        db_col1, db_col2, db_col3 = st.columns(3)
        db_col1.metric("Records Stored", vector_summary.stored_count)
        db_col2.metric("Collection Name", vector_summary.collection_name)
        db_col3.metric("Total Stored Records", vector_summary.total_count)
        st.success(
            f"Stored {vector_summary.stored_count} record(s) in ChromaDB collection "
            f"'{vector_summary.collection_name}' "
            f"(Total records stored: {vector_summary.total_count})."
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
        try:
            collection_info = get_collection_info()
            if collection_info.total_count > 0:
                st.caption(
                    f"ChromaDB collection '{collection_info.collection_name}' currently "
                    f"stores {collection_info.total_count} persisted record(s)."
                )
        except Exception:
            pass
        return

    logger.info(
        "Received uploaded file '%s' (%d bytes).",
        uploaded_file.name,
        uploaded_file.size,
    )

    pdf_bytes = uploaded_file.getvalue()
    document_hash = hashlib.sha256(pdf_bytes).hexdigest()
    file_signature = f"{uploaded_file.name}:{document_hash}"
    cached_payload = st.session_state.get("processed_payload")

    if (
        st.session_state.get("processed_file_signature") == file_signature
        and cached_payload is not None
    ):
        result, chunks, embedded_chunks, vector_summary = cached_payload
        render_extraction_results(
            result,
            chunks,
            embedded_chunks,
            vector_summary=vector_summary,
        )
        return

    extraction_cache = st.session_state.setdefault("extraction_cache_by_file", {})
    if file_signature in extraction_cache:
        result, chunks = extraction_cache[file_signature]
    else:
        try:
            with st.spinner("Extracting and chunking PDF text..."):
                result = extract_text_from_bytes(
                    pdf_bytes=pdf_bytes,
                    filename=uploaded_file.name,
                )
                chunks = split_text_into_chunks(result)
            extraction_cache[file_signature] = (result, chunks)
        except (PDFExtractionError, ValueError) as exc:
            logger.warning("Handled PDF error for '%s': %s", uploaded_file.name, exc)
            st.error(str(exc))
            return
        except Exception:
            logger.exception("Unexpected error while processing '%s'.", uploaded_file.name)
            st.error("An unexpected error occurred while processing the PDF.")
            return

    embedding_cache_by_file = st.session_state.setdefault("embedding_cache_by_file", {})
    file_vector_cache: dict[str, list[float]] = embedding_cache_by_file.setdefault(
        file_signature, {}
    )

    embedded_chunks: list[EmbeddedChunk] = []
    embedding_error: str | None = None

    if chunks:
        progress_bar = st.progress(0.0)
        status_placeholder = st.empty()

        def update_progress(progress: EmbeddingProgress) -> None:
            ratio = (
                progress.completed_unique_texts / progress.total_unique_texts
                if progress.total_unique_texts > 0
                else 0.0
            )
            progress_bar.progress(min(max(ratio, 0.0), 1.0))
            status_placeholder.caption(progress.message)

        try:
            embedded_chunks = generate_embeddings(
                chunks,
                cached_vectors=file_vector_cache,
                progress_callback=update_progress,
            )
        except (EmbeddingError, ValueError) as exc:
            logger.warning("Embedding failed for '%s': %s", uploaded_file.name, exc)
            embedding_error = str(exc)
            if isinstance(exc, EmbeddingError) and exc.partial_vectors:
                file_vector_cache.update(exc.partial_vectors)
            embedded_chunks = [
                EmbeddedChunk(
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    page_number=chunk.page_number,
                    embedding=list(file_vector_cache[chunk.text]),
                )
                for chunk in chunks
                if chunk.text in file_vector_cache
            ]
        except Exception:
            logger.exception("Unexpected embedding error for '%s'.", uploaded_file.name)
            embedding_error = "An unexpected error occurred while generating embeddings."
        finally:
            progress_bar.empty()
            status_placeholder.empty()

    vector_summary: VectorStoreSummary | None = None
    vector_error: str | None = None

    if embedding_error is None and embedded_chunks:
        try:
            with st.spinner("Storing embeddings in ChromaDB..."):
                vector_summary = store_embedded_chunks(
                    embedded_chunks=embedded_chunks,
                    filename=uploaded_file.name,
                    document_hash=document_hash,
                )
        except (VectorStoreError, ValueError) as exc:
            logger.warning("ChromaDB storage failed for '%s': %s", uploaded_file.name, exc)
            vector_error = str(exc)
        except Exception:
            logger.exception("Unexpected ChromaDB error for '%s'.", uploaded_file.name)
            vector_error = "An unexpected error occurred while storing embeddings in ChromaDB."

    if embedding_error is None and vector_error is None:
        st.session_state["processed_file_signature"] = file_signature
        st.session_state["processed_payload"] = (
            result,
            chunks,
            embedded_chunks,
            vector_summary,
        )

    render_extraction_results(
        result,
        chunks,
        embedded_chunks,
        embedding_error=embedding_error,
        vector_summary=vector_summary,
        vector_error=vector_error,
    )


if __name__ == "__main__":
    main()
