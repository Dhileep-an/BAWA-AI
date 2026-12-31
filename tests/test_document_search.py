"""Automated tests for BAWA Local Document Intelligence."""

from __future__ import annotations

import os
import tempfile
import time
import unittest
from pathlib import Path

import docx

from ai_engine import AIEngine
from document_search import (
    DocumentIndex,
    DocumentLoadError,
    DocumentRAG,
    DocumentRetriever,
    EmbeddingClient,
    EmbeddingError,
    chunk_segments,
    discover_files,
    format_citations,
    load_document,
)


def _write_minimal_pdf(path: Path, text: str) -> None:
    """Write a minimal single-page valid PDF containing `text`."""
    safe = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({safe}) Tj ET".encode("latin-1")
    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n",
        f"4 0 obj << /Length {len(stream)} >> stream\n".encode("ascii") + stream + b"\nendstream endobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    path.write_bytes(bytes(out))


class TestDocumentSearch(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

        self.txt_path = self.root / "notes.txt"
        self.txt_path.write_text(
            "Python uses indentation to define code blocks. Lists are mutable ordered collections. "
            * 12,
            encoding="utf-8",
        )

        self.md_path = self.root / "guide.md"
        self.md_path.write_text(
            "# BAWA Guide\n\nBAWA runs completely offline using Ollama and Phi-4 Mini on Windows 11.\n",
            encoding="utf-8",
        )

        self.docx_path = self.root / "study.docx"
        d = docx.Document()
        d.add_paragraph("SQLite stores local data in a single file without requiring a database server.")
        d.save(str(self.docx_path))

        self.pdf_path = self.root / "sample.pdf"
        _write_minimal_pdf(self.pdf_path, "Cosine similarity measures the angle between two embedding vectors.")

        self.empty_path = self.root / "empty.txt"
        self.empty_path.write_text("   \n  ", encoding="utf-8")

        self.unsupported_path = self.root / "data.xyz"
        self.unsupported_path.write_text("unsupported", encoding="utf-8")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_loaders_and_errors(self) -> None:
        txt_segs = load_document(self.txt_path)
        self.assertEqual(len(txt_segs), 1)
        self.assertEqual(txt_segs[0].filename, "notes.txt")

        md_segs = load_document(self.md_path)
        self.assertIn("Phi-4 Mini", md_segs[0].text)

        docx_segs = load_document(self.docx_path)
        self.assertIn("SQLite", docx_segs[0].text)

        pdf_segs = load_document(self.pdf_path)
        self.assertEqual(pdf_segs[0].page_number, 1)
        self.assertIn("Cosine similarity", pdf_segs[0].text)

        with self.assertRaises(DocumentLoadError):
            load_document(self.empty_path)

        with self.assertRaises(DocumentLoadError):
            load_document(self.unsupported_path)

    def test_chunking_and_folder_discovery(self) -> None:
        files = discover_files(self.root)
        names = {f.name for f in files}
        self.assertTrue({"notes.txt", "guide.md", "study.docx", "sample.pdf"}.issubset(names))
        self.assertNotIn("data.xyz", names)

        segs = load_document(self.txt_path)
        chunks = chunk_segments(segs, chunk_size=700, overlap=100)
        self.assertGreaterEqual(len(chunks), 2)
        for c in chunks:
            self.assertLessEqual(len(c.text), 700)

    def test_missing_embedding_model_handled(self) -> None:
        bad_client = EmbeddingClient(model="nonexistent-model-xyz")
        ok, msg = bad_client.check_model()
        self.assertFalse(ok)
        self.assertIn("not installed", msg)
        with self.assertRaises(EmbeddingError):
            bad_client.embed("hello world")

    def test_end_to_end_index_search_reindex_delete_and_citations(self) -> None:
        db_path = self.root / "docs.db"
        index = DocumentIndex(db_path=db_path)
        embed_client = EmbeddingClient()
        retriever = DocumentRetriever(index=index, embeddings=embed_client)

        ok, fail, _ = retriever.index_folder(self.root)
        self.assertGreaterEqual(ok, 4)
        self.assertGreaterEqual(fail, 1)  # empty.txt fails gracefully

        results = retriever.search("What measures the angle between embedding vectors?", top_k=3)
        self.assertGreater(len(results), 0)
        self.assertEqual(results[0].filename, "sample.pdf")
        self.assertEqual(results[0].page_number, 1)

        citations = format_citations(results)
        self.assertIn("sample.pdf (Page 1)", citations)

        # Reindex after modifying guide.md
        time.sleep(0.05)
        self.md_path.write_text(
            "# BAWA Guide Updated\n\nUpdated offline vector search note.\n",
            encoding="utf-8",
        )
        os.utime(self.md_path, None)
        updated, _, _ = retriever.reindex_modified()
        self.assertEqual(updated, 1)

        # Delete a document
        docs_before = retriever.list_documents()
        retriever.remove_document(docs_before[0].id)
        docs_after = retriever.list_documents()
        self.assertEqual(len(docs_after), len(docs_before) - 1)

        # Verify RAG prompt builds cleanly with untrusted-data framing
        rag = DocumentRAG(retriever, AIEngine())
        messages = rag.build_messages("Explain cosine similarity", results[:1])
        self.assertIn("untrusted reference data", messages[0]["content"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
