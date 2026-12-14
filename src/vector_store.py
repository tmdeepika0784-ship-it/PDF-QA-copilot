"""Persistent ChromaDB vector storage for embedded PDF chunks."""

from collections.abc import Sequence
from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Any

from src.config import CHROMA_COLLECTION_NAME, CHROMA_PERSIST_DIR
from src.embedding import EmbeddedChunk

try:
    import chromadb
except ImportError:  # Allows clear error handling if chromadb is not installed yet
    chromadb = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

DEFAULT_UPSERT_BATCH_SIZE = 100


class VectorStoreError(Exception):
    """Raised when ChromaDB initialization, collection access, or storage fails."""


@dataclass(frozen=True)
class VectorStoreSummary:
    """Summary returned after storing embedded chunks in ChromaDB."""

    collection_name: str
    stored_count: int
    total_count: int
    persist_directory: str


@dataclass(frozen=True)
class CollectionInfo:
    """Basic metadata and record count for a ChromaDB collection."""

    collection_name: str
    total_count: int
    persist_directory: str
    metadata: dict[str, Any]


def build_chroma_record_id(document_hash: str, chunk_id: str) -> str:
    """Build a unique ChromaDB record ID scoped to a specific PDF document hash."""
    cleaned_hash = document_hash.strip()
    cleaned_chunk_id = chunk_id.strip()
    if not cleaned_hash:
        raise ValueError("document_hash must be a non-empty string.")
    if not cleaned_chunk_id:
        raise ValueError("chunk_id must be a non-empty string.")
    return f"{cleaned_hash}:{cleaned_chunk_id}"


def _resolve_persist_dir(persist_directory: Path | str | None) -> Path:
    """Resolve the ChromaDB persistence directory at call time."""
    return Path(persist_directory) if persist_directory is not None else Path(CHROMA_PERSIST_DIR)


def get_chroma_client(persist_directory: Path | str | None = None) -> Any:
    """Initialize and return a persistent local ChromaDB client."""
    if chromadb is None:
        logger.error("chromadb package is not installed.")
        raise VectorStoreError(
            "The 'chromadb' package is not installed. Run: pip install -r requirements.txt"
        )

    persist_path = _resolve_persist_dir(persist_directory)
    try:
        persist_path.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(persist_path))
        logger.info("Initialized ChromaDB PersistentClient at '%s'.", persist_path)
        return client
    except Exception as exc:
        logger.exception("Failed to initialize ChromaDB at '%s'.", persist_path)
        raise VectorStoreError(
            f"Could not initialize ChromaDB storage at '{persist_path}'."
        ) from exc


def get_or_create_collection(
    client: Any | None = None,
    collection_name: str = CHROMA_COLLECTION_NAME,
    persist_directory: Path | str | None = None,
) -> Any:
    """Create or retrieve a persistent ChromaDB collection by name."""
    cleaned_name = collection_name.strip() if isinstance(collection_name, str) else ""
    if not cleaned_name:
        raise ValueError("collection_name must be a non-empty string.")

    active_client = (
        client if client is not None else get_chroma_client(persist_directory)
    )

    try:
        collection = active_client.get_or_create_collection(name=cleaned_name)
        logger.debug("Using ChromaDB collection '%s'.", cleaned_name)
        return collection
    except VectorStoreError:
        raise
    except Exception as exc:
        logger.exception("Failed to get or create ChromaDB collection '%s'.", cleaned_name)
        raise VectorStoreError(
            f"Could not access ChromaDB collection '{cleaned_name}'."
        ) from exc


def _validate_embedded_chunks(chunks: Sequence[EmbeddedChunk]) -> int | None:
    """Validate chunk fields and return the shared embedding dimension."""
    expected_dim: int | None = None
    for index, chunk in enumerate(chunks):
        if not chunk.chunk_id or not chunk.chunk_id.strip():
            raise ValueError(f"Chunk at index {index} has an empty chunk_id.")
        if not chunk.text or not chunk.text.strip():
            raise ValueError(f"Chunk '{chunk.chunk_id}' has empty text.")
        if isinstance(chunk.page_number, bool) or chunk.page_number < 1:
            raise ValueError(
                f"Chunk '{chunk.chunk_id}' has invalid page_number: {chunk.page_number}."
            )
        if not chunk.embedding:
            raise ValueError(f"Chunk '{chunk.chunk_id}' has an empty embedding vector.")

        dim = len(chunk.embedding)
        if expected_dim is None:
            expected_dim = dim
        elif dim != expected_dim:
            raise ValueError(
                f"Chunk '{chunk.chunk_id}' has {dim} dimensions, expected {expected_dim}."
            )

    return expected_dim


def store_embedded_chunks(
    embedded_chunks: Sequence[EmbeddedChunk],
    filename: str,
    document_hash: str,
    collection_name: str = CHROMA_COLLECTION_NAME,
    persist_directory: Path | str | None = None,
    client: Any | None = None,
    batch_size: int = DEFAULT_UPSERT_BATCH_SIZE,
) -> VectorStoreSummary:
    """Upsert embedded PDF chunks and metadata into persistent ChromaDB storage."""
    cleaned_filename = filename.strip() if isinstance(filename, str) else ""
    cleaned_hash = document_hash.strip() if isinstance(document_hash, str) else ""
    if not cleaned_filename:
        raise ValueError("filename must be a non-empty string.")
    if not cleaned_hash:
        raise ValueError("document_hash must be a non-empty string.")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")

    persist_path_str = str(_resolve_persist_dir(persist_directory))
    collection = get_or_create_collection(
        client=client,
        collection_name=collection_name,
        persist_directory=persist_directory,
    )

    if not embedded_chunks:
        logger.info("No embedded chunks to store in ChromaDB.")
        total_count = int(collection.count())
        return VectorStoreSummary(
            collection_name=collection.name,
            stored_count=0,
            total_count=total_count,
            persist_directory=persist_path_str,
        )

    _validate_embedded_chunks(embedded_chunks)

    ids: list[str] = []
    documents: list[str] = []
    embeddings: list[list[float]] = []
    metadatas: list[dict[str, Any]] = []

    for chunk in embedded_chunks:
        ids.append(build_chroma_record_id(cleaned_hash, chunk.chunk_id))
        documents.append(chunk.text)
        embeddings.append([float(value) for value in chunk.embedding])
        metadatas.append(
            {
                "filename": cleaned_filename,
                "document_hash": cleaned_hash,
                "page_number": int(chunk.page_number),
                "chunk_id": chunk.chunk_id,
            }
        )

    try:
        for start_idx in range(0, len(ids), batch_size):
            end_idx = start_idx + batch_size
            collection.upsert(
                ids=ids[start_idx:end_idx],
                documents=documents[start_idx:end_idx],
                embeddings=embeddings[start_idx:end_idx],
                metadatas=metadatas[start_idx:end_idx],
            )
        total_count = int(collection.count())
    except Exception as exc:
        logger.exception(
            "Failed to store %d embedded chunk(s) in ChromaDB collection '%s'.",
            len(embedded_chunks),
            collection.name,
        )
        raise VectorStoreError(
            "Failed to store embeddings in ChromaDB. Check logs for details."
        ) from exc

    logger.info(
        "Stored %d chunk(s) for '%s' in ChromaDB collection '%s' (total records: %d).",
        len(embedded_chunks),
        cleaned_filename,
        collection.name,
        total_count,
    )

    return VectorStoreSummary(
        collection_name=collection.name,
        stored_count=len(embedded_chunks),
        total_count=total_count,
        persist_directory=persist_path_str,
    )


def get_collection_count(
    collection_name: str = CHROMA_COLLECTION_NAME,
    persist_directory: Path | str | None = None,
    client: Any | None = None,
) -> int:
    """Return the total number of records stored in the ChromaDB collection."""
    collection = get_or_create_collection(
        client=client,
        collection_name=collection_name,
        persist_directory=persist_directory,
    )
    try:
        return int(collection.count())
    except Exception as exc:
        logger.exception(
            "Failed to retrieve record count for ChromaDB collection '%s'.",
            collection.name,
        )
        raise VectorStoreError(
            f"Could not read record count for collection '{collection.name}'."
        ) from exc


def get_collection_info(
    collection_name: str = CHROMA_COLLECTION_NAME,
    persist_directory: Path | str | None = None,
    client: Any | None = None,
) -> CollectionInfo:
    """Retrieve basic information about the persistent ChromaDB collection."""
    collection = get_or_create_collection(
        client=client,
        collection_name=collection_name,
        persist_directory=persist_directory,
    )
    try:
        total_count = int(collection.count())
        metadata = dict(getattr(collection, "metadata", None) or {})
    except Exception as exc:
        logger.exception(
            "Failed to retrieve info for ChromaDB collection '%s'.",
            collection.name,
        )
        raise VectorStoreError(
            f"Could not read collection info for '{collection.name}'."
        ) from exc

    return CollectionInfo(
        collection_name=collection.name,
        total_count=total_count,
        persist_directory=str(_resolve_persist_dir(persist_directory)),
        metadata=metadata,
    )


def retrieve_relevant_chunks(query: str, top_k: int = 4) -> list[str]:
    """Retrieve the most relevant text chunks from ChromaDB for a user query."""
    raise NotImplementedError(
        "Similarity search will be implemented in an upcoming milestone."
    )
