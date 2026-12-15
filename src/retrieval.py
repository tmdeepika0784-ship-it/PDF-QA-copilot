"""Semantic search orchestration connecting query embeddings and ChromaDB retrieval."""

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Any

from src.config import CHROMA_COLLECTION_NAME, EMBEDDING_MODEL
from src.embedding import generate_query_embedding
from src.vector_store import (
    DEFAULT_TOP_K,
    RetrievedChunk,
    get_collection_distance_metric,
    get_or_create_collection,
    query_similar_chunks,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SearchResponse:
    """Structured semantic search results returned for a natural-language query."""

    query: str
    results: list[RetrievedChunk]
    top_k: int
    document_hash: str | None
    distance_metric: str


def search_relevant_chunks(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    document_hash: str | None = None,
    *,
    embedding_model: str = EMBEDDING_MODEL,
    collection_name: str = CHROMA_COLLECTION_NAME,
    persist_directory: Path | str | None = None,
    api_key: str | None = None,
    embedding_client: Any | None = None,
    vector_client: Any | None = None,
) -> SearchResponse:
    """Embed a natural-language question and retrieve top-k matching PDF chunks."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Please enter a non-empty search question.")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    cleaned_query = query.strip()
    cleaned_hash: str | None = None
    if document_hash is not None:
        if not isinstance(document_hash, str) or not document_hash.strip():
            raise ValueError("document_hash must be a non-empty string when provided.")
        cleaned_hash = document_hash.strip()

    logger.info(
        "Running semantic search (top_k=%d, filter=%s).",
        top_k,
        cleaned_hash[:12] if cleaned_hash else "none",
    )

    query_embedding = generate_query_embedding(
        query=cleaned_query,
        model=embedding_model,
        api_key=api_key,
        client=embedding_client,
    )

    results = query_similar_chunks(
        query_embedding=query_embedding,
        top_k=top_k,
        document_hash=cleaned_hash,
        collection_name=collection_name,
        persist_directory=persist_directory,
        client=vector_client,
    )

    if results:
        distance_metric = results[0].distance_metric
    else:
        collection = get_or_create_collection(
            client=vector_client,
            collection_name=collection_name,
            persist_directory=persist_directory,
        )
        distance_metric = get_collection_distance_metric(collection)

    return SearchResponse(
        query=cleaned_query,
        results=results,
        top_k=top_k,
        document_hash=cleaned_hash,
        distance_metric=distance_metric,
    )
