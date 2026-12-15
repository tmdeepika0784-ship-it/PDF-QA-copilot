"""Unit tests for Milestone 5 semantic search, query embeddings, and retrieval."""

import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from src.embedding import (
    APIError,
    EmbeddedChunk,
    EmbeddingError,
    QUERY_TASK_TYPE,
    generate_query_embedding,
)
from src.retrieval import SearchResponse, search_relevant_chunks
from src.vector_store import (
    RetrievedChunk,
    VectorStoreError,
    list_stored_documents,
    query_similar_chunks,
    store_embedded_chunks,
)


def _mock_query_client(vector: list[float]) -> MagicMock:
    """Create a mock Gemini client returning a single query embedding vector."""
    client = MagicMock()
    client.models.embed_content.return_value = SimpleNamespace(
        embeddings=[SimpleNamespace(values=vector)]
    )
    return client


class TestQueryEmbedding(unittest.TestCase):
    """Tests for query embedding generation with RETRIEVAL_QUERY task type."""

    def test_generate_query_embedding_uses_retrieval_query_task_type(self) -> None:
        mock_client = _mock_query_client([0.2, 0.4, 0.6, 0.8])

        vector = generate_query_embedding(
            "What is the project budget?",
            model="gemini-embedding-001",
            client=mock_client,
        )

        self.assertEqual(vector, [0.2, 0.4, 0.6, 0.8])
        mock_client.models.embed_content.assert_called_once()
        call_kwargs = mock_client.models.embed_content.call_args.kwargs
        self.assertEqual(call_kwargs["model"], "gemini-embedding-001")
        self.assertEqual(call_kwargs["contents"], "What is the project budget?")
        config_obj = call_kwargs["config"]
        task_type = (
            config_obj["task_type"]
            if isinstance(config_obj, dict)
            else getattr(config_obj, "task_type", None)
        )
        self.assertEqual(task_type, QUERY_TASK_TYPE)
        self.assertEqual(task_type, "RETRIEVAL_QUERY")

    def test_invalid_query_raises_value_error(self) -> None:
        for bad_query in ["", "   \n\t  ", None]:
            with self.subTest(query=bad_query):
                with self.assertRaises(ValueError):
                    generate_query_embedding(bad_query)  # type: ignore[arg-type]

    def test_missing_api_key_or_api_error_raises_embedding_error(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(EmbeddingError):
                generate_query_embedding("Valid question")

        mock_client = MagicMock()
        mock_client.models.embed_content.side_effect = APIError(
            429,
            {"error": {"code": 429, "message": "quota hit", "status": "RESOURCE_EXHAUSTED"}},
        )
        with self.assertRaises(EmbeddingError):
            generate_query_embedding("Valid question", client=mock_client)


class TestChromaSemanticSearchAndRetrieval(unittest.TestCase):
    """Tests for ChromaDB top-k querying, filtering, ordering, and orchestration."""

    def _seed_two_pdfs(self, db_path: Path) -> None:
        doc_a = [
            EmbeddedChunk(
                chunk_id="page-1-chunk-1",
                text="Quarterly revenue grew 20 percent.",
                page_number=1,
                embedding=[1.0, 0.0, 0.0, 0.0],
            ),
            EmbeddedChunk(
                chunk_id="page-2-chunk-1",
                text="Operating expenses remained flat.",
                page_number=2,
                embedding=[0.7, 0.7, 0.0, 0.0],
            ),
        ]
        doc_b = [
            EmbeddedChunk(
                chunk_id="page-1-chunk-1",
                text="Security policy requires MFA.",
                page_number=1,
                embedding=[0.0, 0.0, 1.0, 0.0],
            ),
            EmbeddedChunk(
                chunk_id="page-4-chunk-2",
                text="Annual revenue target is $10M.",
                page_number=4,
                embedding=[0.9, 0.1, 0.0, 0.0],
            ),
        ]
        store_embedded_chunks(
            doc_a,
            filename="finance.pdf",
            document_hash="hash_finance",
            collection_name="pdf_chunks",
            persist_directory=db_path,
        )
        store_embedded_chunks(
            doc_b,
            filename="policy.pdf",
            document_hash="hash_policy",
            collection_name="pdf_chunks",
            persist_directory=db_path,
        )

    def test_top_k_retrieval_orders_by_relevance_and_preserves_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "chroma_search"
            self._seed_two_pdfs(db_path)

            mock_client = _mock_query_client([1.0, 0.0, 0.0, 0.0])
            response = search_relevant_chunks(
                query="What happened to revenue?",
                top_k=3,
                collection_name="pdf_chunks",
                persist_directory=db_path,
                embedding_client=mock_client,
            )

            self.assertIsInstance(response, SearchResponse)
            self.assertEqual(len(response.results), 3)
            self.assertTrue(all(isinstance(item, RetrievedChunk) for item in response.results))

            # Closest vector is [1, 0, 0, 0] (finance.pdf page 1), next [0.9, 0.1, 0, 0] (policy.pdf page 4)
            self.assertEqual(response.results[0].filename, "finance.pdf")
            self.assertEqual(response.results[0].page_number, 1)
            self.assertEqual(response.results[0].chunk_id, "page-1-chunk-1")
            self.assertEqual(response.results[0].document_hash, "hash_finance")
            self.assertIn("Quarterly revenue", response.results[0].text)

            self.assertEqual(response.results[1].filename, "policy.pdf")
            self.assertEqual(response.results[1].page_number, 4)
            self.assertEqual(response.results[1].chunk_id, "page-4-chunk-2")
            self.assertEqual(response.results[1].document_hash, "hash_policy")

            distances = [item.distance for item in response.results]
            self.assertEqual(distances, sorted(distances))

    def test_filtering_by_document_hash_scopes_results_to_single_pdf(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "chroma_filter"
            self._seed_two_pdfs(db_path)

            mock_client = _mock_query_client([1.0, 0.0, 0.0, 0.0])
            response = search_relevant_chunks(
                query="Revenue details",
                top_k=5,
                document_hash="hash_policy",
                collection_name="pdf_chunks",
                persist_directory=db_path,
                embedding_client=mock_client,
            )

            self.assertEqual(len(response.results), 2)
            self.assertTrue(all(r.document_hash == "hash_policy" for r in response.results))
            self.assertTrue(all(r.filename == "policy.pdf" for r in response.results))

            # Filtering with a hash not in DB returns empty results gracefully
            empty_response = search_relevant_chunks(
                query="Revenue details",
                top_k=5,
                document_hash="non_existent_hash",
                collection_name="pdf_chunks",
                persist_directory=db_path,
                embedding_client=_mock_query_client([1.0, 0.0, 0.0, 0.0]),
            )
            self.assertEqual(empty_response.results, [])

    def test_empty_collection_returns_empty_results_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "chroma_empty_query"
            results = query_similar_chunks(
                query_embedding=[0.1, 0.2, 0.3],
                top_k=3,
                collection_name="pdf_chunks",
                persist_directory=db_path,
            )
            self.assertEqual(results, [])
            self.assertEqual(
                list_stored_documents(
                    collection_name="pdf_chunks", persist_directory=db_path
                ),
                [],
            )

    def test_list_stored_documents_returns_unique_pdfs_and_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "chroma_docs"
            self._seed_two_pdfs(db_path)

            docs = list_stored_documents(
                collection_name="pdf_chunks",
                persist_directory=db_path,
            )
            self.assertEqual(
                [(d.filename, d.document_hash, d.chunk_count) for d in docs],
                [
                    ("finance.pdf", "hash_finance", 2),
                    ("policy.pdf", "hash_policy", 2),
                ],
            )

    def test_invalid_inputs_and_database_errors_raise_expected_exceptions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "chroma_invalid"

            with self.assertRaises(ValueError):
                search_relevant_chunks("   ", persist_directory=db_path)

            with self.assertRaises(ValueError):
                search_relevant_chunks("Valid query", top_k=0, persist_directory=db_path)

            with self.assertRaises(ValueError):
                search_relevant_chunks(
                    "Valid query", document_hash="   ", persist_directory=db_path
                )

            with self.assertRaises(ValueError):
                query_similar_chunks([], persist_directory=db_path)

        mock_collection = MagicMock()
        mock_collection.name = "pdf_chunks"
        mock_collection.count.return_value = 5
        mock_collection.metadata = {"hnsw:space": "cosine"}
        mock_collection.query.side_effect = RuntimeError("corrupted index")
        mock_vector_client = MagicMock()
        mock_vector_client.get_or_create_collection.return_value = mock_collection

        with self.assertRaises(VectorStoreError):
            search_relevant_chunks(
                query="What is the policy?",
                embedding_client=_mock_query_client([0.1, 0.2, 0.3]),
                vector_client=mock_vector_client,
            )


if __name__ == "__main__":
    unittest.main()
