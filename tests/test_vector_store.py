"""Unit tests for Milestone 4 persistent ChromaDB vector storage."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import src.vector_store as vector_store_module
from src.embedding import EmbeddedChunk
from src.vector_store import (
    CollectionInfo,
    VectorStoreError,
    VectorStoreSummary,
    build_chroma_record_id,
    get_chroma_client,
    get_collection_count,
    get_collection_info,
    get_or_create_collection,
    store_embedded_chunks,
)


def _mock_vector(seed: float, dimensions: int = 3072) -> list[float]:
    """Build a deterministic mock embedding vector without calling Gemini."""
    return [seed + (idx * 0.0001) for idx in range(dimensions)]


class TestChromaVectorStore(unittest.TestCase):
    """Tests covering persistent ChromaDB client, collections, upsert, and errors."""

    def test_database_initialization_and_collection_creation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "chroma_test_db"
            client = get_chroma_client(db_path)

            self.assertTrue(db_path.is_dir())
            collection = get_or_create_collection(
                client=client,
                collection_name="test_collection",
                persist_directory=db_path,
            )
            self.assertEqual(collection.name, "test_collection")
            self.assertEqual(
                get_collection_count(
                    collection_name="test_collection",
                    persist_directory=db_path,
                    client=client,
                ),
                0,
            )

            info = get_collection_info(
                collection_name="test_collection",
                persist_directory=db_path,
                client=client,
            )
            self.assertIsInstance(info, CollectionInfo)
            self.assertEqual(info.collection_name, "test_collection")
            self.assertEqual(info.total_count, 0)

    def test_store_embeddings_preserves_metadata_and_persists_across_restarts(self) -> None:
        chunks = [
            EmbeddedChunk(
                chunk_id="page-1-chunk-1",
                text="First page content.",
                page_number=1,
                embedding=_mock_vector(0.1),
            ),
            EmbeddedChunk(
                chunk_id="page-3-chunk-1",
                text="Third page content.",
                page_number=3,
                embedding=_mock_vector(0.2),
            ),
        ]

        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "chroma_persist"
            summary = store_embedded_chunks(
                embedded_chunks=chunks,
                filename="report.pdf",
                document_hash="hash_report_v1",
                collection_name="pdf_chunks",
                persist_directory=db_path,
            )

            self.assertIsInstance(summary, VectorStoreSummary)
            self.assertEqual(summary.collection_name, "pdf_chunks")
            self.assertEqual(summary.stored_count, 2)
            self.assertEqual(summary.total_count, 2)

            # Simulate restart by opening a brand-new PersistentClient on the same path
            restarted_client = get_chroma_client(db_path)
            self.assertEqual(
                get_collection_count(
                    collection_name="pdf_chunks",
                    persist_directory=db_path,
                    client=restarted_client,
                ),
                2,
            )

            collection = get_or_create_collection(
                client=restarted_client,
                collection_name="pdf_chunks",
                persist_directory=db_path,
            )
            stored = collection.get(
                ids=[
                    build_chroma_record_id("hash_report_v1", "page-1-chunk-1"),
                    build_chroma_record_id("hash_report_v1", "page-3-chunk-1"),
                ],
                include=["documents", "metadatas", "embeddings"],
            )

            self.assertEqual(stored["documents"], ["First page content.", "Third page content."])
            self.assertEqual(
                stored["metadatas"],
                [
                    {
                        "filename": "report.pdf",
                        "document_hash": "hash_report_v1",
                        "page_number": 1,
                        "chunk_id": "page-1-chunk-1",
                    },
                    {
                        "filename": "report.pdf",
                        "document_hash": "hash_report_v1",
                        "page_number": 3,
                        "chunk_id": "page-3-chunk-1",
                    },
                ],
            )
            self.assertEqual(len(stored["embeddings"][0]), 3072)
            self.assertAlmostEqual(stored["embeddings"][0][0], 0.1, places=5)

    def test_unique_ids_across_different_pdfs_do_not_overwrite(self) -> None:
        doc_a_chunks = [
            EmbeddedChunk(
                chunk_id="page-1-chunk-1",
                text="Document A text.",
                page_number=1,
                embedding=_mock_vector(0.1, dimensions=8),
            )
        ]
        doc_b_chunks = [
            EmbeddedChunk(
                chunk_id="page-1-chunk-1",
                text="Document B text.",
                page_number=1,
                embedding=_mock_vector(0.5, dimensions=8),
            )
        ]

        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "chroma_multi_pdf"
            summary_a = store_embedded_chunks(
                embedded_chunks=doc_a_chunks,
                filename="doc_a.pdf",
                document_hash="hash_a",
                collection_name="pdf_chunks",
                persist_directory=db_path,
            )
            summary_b = store_embedded_chunks(
                embedded_chunks=doc_b_chunks,
                filename="doc_b.pdf",
                document_hash="hash_b",
                collection_name="pdf_chunks",
                persist_directory=db_path,
            )

            self.assertEqual(summary_a.total_count, 1)
            self.assertEqual(summary_b.stored_count, 1)
            self.assertEqual(summary_b.total_count, 2)

    def test_upsert_prevents_duplicates_when_same_pdf_reprocessed(self) -> None:
        chunks = [
            EmbeddedChunk(
                chunk_id="page-1-chunk-1",
                text="Original text.",
                page_number=1,
                embedding=_mock_vector(0.2, dimensions=8),
            )
        ]
        updated_chunks = [
            EmbeddedChunk(
                chunk_id="page-1-chunk-1",
                text="Updated text.",
                page_number=1,
                embedding=_mock_vector(0.3, dimensions=8),
            )
        ]

        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "chroma_upsert"
            first = store_embedded_chunks(
                embedded_chunks=chunks,
                filename="manual.pdf",
                document_hash="same_hash_123",
                collection_name="pdf_chunks",
                persist_directory=db_path,
            )
            second = store_embedded_chunks(
                embedded_chunks=updated_chunks,
                filename="manual.pdf",
                document_hash="same_hash_123",
                collection_name="pdf_chunks",
                persist_directory=db_path,
            )

            self.assertEqual(first.total_count, 1)
            self.assertEqual(second.total_count, 1)

            collection = get_or_create_collection(
                collection_name="pdf_chunks",
                persist_directory=db_path,
            )
            record = collection.get(
                ids=[build_chroma_record_id("same_hash_123", "page-1-chunk-1")],
                include=["documents"],
            )
            self.assertEqual(record["documents"], ["Updated text."])

    def test_empty_chunks_returns_zero_stored_without_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "chroma_empty"
            summary = store_embedded_chunks(
                embedded_chunks=[],
                filename="empty.pdf",
                document_hash="hash_empty",
                collection_name="pdf_chunks",
                persist_directory=db_path,
            )
            self.assertEqual(summary.stored_count, 0)
            self.assertEqual(summary.total_count, 0)

    def test_validation_and_database_errors_are_handled_gracefully(self) -> None:
        valid_chunk = EmbeddedChunk(
            chunk_id="page-1-chunk-1",
            text="Valid text",
            page_number=1,
            embedding=[0.1, 0.2, 0.3],
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "chroma_errors"

            with self.assertRaises(ValueError):
                store_embedded_chunks([valid_chunk], filename="", document_hash="abc", persist_directory=db_path)

            with self.assertRaises(ValueError):
                store_embedded_chunks([valid_chunk], filename="a.pdf", document_hash="", persist_directory=db_path)

            with self.assertRaises(ValueError):
                store_embedded_chunks([valid_chunk], filename="a.pdf", document_hash="abc", collection_name="   ", persist_directory=db_path)

            mismatched = [
                valid_chunk,
                EmbeddedChunk(
                    chunk_id="page-1-chunk-2",
                    text="Other",
                    page_number=1,
                    embedding=[0.1, 0.2],
                ),
            ]
            with self.assertRaises(ValueError):
                store_embedded_chunks(mismatched, filename="a.pdf", document_hash="abc", persist_directory=db_path)

        # Simulate ChromaDB raising an unexpected error during upsert
        mock_collection = MagicMock()
        mock_collection.name = "pdf_chunks"
        mock_collection.upsert.side_effect = RuntimeError("disk full")
        mock_client = MagicMock()
        mock_client.get_or_create_collection.return_value = mock_collection

        with self.assertRaises(VectorStoreError):
            store_embedded_chunks(
                [valid_chunk],
                filename="a.pdf",
                document_hash="abc",
                client=mock_client,
            )

        # Simulate missing chromadb dependency
        with patch.object(vector_store_module, "chromadb", None):
            with self.assertRaises(VectorStoreError):
                get_chroma_client("unused_path")


if __name__ == "__main__":
    unittest.main()
