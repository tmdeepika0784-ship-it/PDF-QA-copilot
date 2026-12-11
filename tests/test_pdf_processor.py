"""Unit tests for Milestone 1 & Milestone 2 in src/pdf_processor.py."""

import unittest

import pymupdf

from src.pdf_processor import (
    PDFExtractionResult,
    PageText,
    TextChunk,
    extract_text_from_bytes,
    split_text_into_chunks,
)


def _build_pdf_bytes(page_texts: list[str]) -> bytes:
    """Create an in-memory multi-page PDF for end-to-end extraction + chunking tests."""
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(72, 72, 520, 750), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


class TestSplitTextIntoChunks(unittest.TestCase):
    """Tests covering PDF text chunking and page number preservation."""

    def test_normal_multipage_pdf_content(self) -> None:
        p1_words = " ".join(f"pageone{i}" for i in range(40))
        p2_words = " ".join(f"pagetwo{i}" for i in range(40))
        pdf_bytes = _build_pdf_bytes([p1_words, p2_words])

        extraction = extract_text_from_bytes(pdf_bytes, filename="sample.pdf")
        chunks = split_text_into_chunks(extraction, chunk_size=25, chunk_overlap=5)

        self.assertGreater(len(chunks), 2)
        self.assertTrue(all(isinstance(c, TextChunk) for c in chunks))
        self.assertTrue(all(c.text.strip() != "" for c in chunks))
        self.assertEqual(len({c.chunk_id for c in chunks}), len(chunks))

        page1_text = " ".join(c.text for c in chunks if c.page_number == 1)
        page2_text = " ".join(c.text for c in chunks if c.page_number == 2)
        for i in range(40):
            self.assertIn(f"pageone{i}", page1_text)
            self.assertIn(f"pagetwo{i}", page2_text)

    def test_document_shorter_than_chunk_size(self) -> None:
        pages = [PageText(page_number=1, text="Short document with only a few words.")]
        chunks = split_text_into_chunks(pages, chunk_size=500, chunk_overlap=50)

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].chunk_id, "page-1-chunk-1")
        self.assertEqual(chunks[0].page_number, 1)
        self.assertEqual(chunks[0].text, "Short document with only a few words.")

    def test_text_longer_than_chunk_size_preserves_all_text(self) -> None:
        words = [f"word{i}" for i in range(75)]
        pages = [PageText(page_number=1, text=" ".join(words))]

        chunks = split_text_into_chunks(pages, chunk_size=20, chunk_overlap=4)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(c.text != "" for c in chunks))

        combined = " ".join(c.text for c in chunks)
        for word in words:
            self.assertIn(word, combined)

    def test_chunk_overlap_repeats_expected_tail_tokens(self) -> None:
        tokens = [f"t{i}" for i in range(14)]
        pages = [PageText(page_number=1, text=" ".join(tokens))]

        chunks = split_text_into_chunks(pages, chunk_size=6, chunk_overlap=2)

        self.assertEqual(len(chunks), 3)
        self.assertEqual(chunks[0].text, "t0 t1 t2 t3 t4 t5")
        self.assertEqual(chunks[1].text, "t4 t5 t6 t7 t8 t9")
        self.assertEqual(chunks[2].text, "t8 t9 t10 t11 t12 t13")

    def test_page_numbers_preserved_without_cross_page_mixing(self) -> None:
        pages = [
            PageText(page_number=1, text="alpha1 alpha2 alpha3"),
            PageText(page_number=2, text="beta1 beta2 beta3"),
            PageText(page_number=3, text="gamma1 gamma2 gamma3"),
        ]

        chunks = split_text_into_chunks(pages, chunk_size=10, chunk_overlap=2)

        self.assertEqual(len(chunks), 3)
        self.assertEqual(chunks[0].page_number, 1)
        self.assertEqual(chunks[1].page_number, 2)
        self.assertEqual(chunks[2].page_number, 3)

        self.assertNotIn("beta", chunks[0].text)
        self.assertNotIn("gamma", chunks[1].text)
        self.assertNotIn("alpha", chunks[2].text)

    def test_empty_pages_and_empty_documents(self) -> None:
        self.assertEqual(split_text_into_chunks([]), [])

        empty_result = PDFExtractionResult(
            filename="empty.pdf",
            total_pages=2,
            pages=[
                PageText(page_number=1, text=""),
                PageText(page_number=2, text="   \n\t  "),
            ],
            full_text="",
            non_empty_pages=0,
        )
        self.assertEqual(split_text_into_chunks(empty_result), [])

        mixed_pages = [
            PageText(page_number=1, text="First page content."),
            PageText(page_number=2, text="   "),
            PageText(page_number=3, text="Third page content."),
        ]
        chunks = split_text_into_chunks(mixed_pages, chunk_size=50, chunk_overlap=10)
        self.assertEqual([c.page_number for c in chunks], [1, 3])
        self.assertEqual([c.chunk_id for c in chunks], ["page-1-chunk-1", "page-3-chunk-1"])

    def test_invalid_chunk_size_and_overlap_raise_value_error(self) -> None:
        pages = [PageText(page_number=1, text="Sample text.")]

        invalid_configs = [
            (0, 0),
            (-10, 0),
            (10, -1),
            (10, 10),
            (10, 15),
            (True, 0),
        ]
        for size, overlap in invalid_configs:
            with self.subTest(chunk_size=size, chunk_overlap=overlap):
                with self.assertRaises(ValueError):
                    split_text_into_chunks(pages, chunk_size=size, chunk_overlap=overlap)


if __name__ == "__main__":
    unittest.main()
