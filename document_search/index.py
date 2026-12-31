"""SQLite local vector index with pure-Python cosine similarity search."""

from __future__ import annotations

import contextlib
import json
import math
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .chunker import Chunk

DEFAULT_INDEX_DB = Path(__file__).resolve().parent.parent / "data" / "documents.db"


class IndexError(Exception):
    """Raised when a document index SQLite operation fails."""


@dataclass
class IndexedDocument:
    """Summary metadata for a document stored in the index."""

    id: int
    file_path: str
    filename: str
    mtime: float
    file_size: int
    extension: str
    chunk_count: int


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    denom = math.sqrt(norm_a) * math.sqrt(norm_b)
    if denom == 0.0:
        return 0.0
    return dot / denom


class DocumentIndex:
    """Local SQLite store for documents, text chunks, and embedding vectors."""

    def __init__(self, db_path: Path | str = DEFAULT_INDEX_DB) -> None:
        self.db_path = Path(db_path)
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._init_db()
        except (OSError, sqlite3.Error) as exc:
            raise IndexError(f"Failed to initialize document index: {exc}") from exc

    @contextlib.contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    file_path TEXT NOT NULL UNIQUE,
                    filename TEXT NOT NULL,
                    mtime REAL NOT NULL,
                    file_size INTEGER NOT NULL,
                    extension TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id INTEGER NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    page_number INTEGER,
                    text TEXT NOT NULL,
                    embedding TEXT NOT NULL,
                    metadata TEXT NOT NULL,
                    FOREIGN KEY(document_id) REFERENCES documents(id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(document_id);
                """
            )
            conn.commit()

    def upsert_document(
        self,
        file_path: str,
        filename: str,
        mtime: float,
        file_size: int,
        extension: str,
        chunks: Sequence[Chunk],
        embeddings: Sequence[Sequence[float]],
    ) -> int:
        """Insert or replace a document and all of its chunk embeddings."""
        if len(chunks) != len(embeddings):
            raise IndexError("Number of chunks and embeddings must match.")

        try:
            with self._connect() as conn:
                existing = conn.execute(
                    "SELECT id FROM documents WHERE file_path = ?",
                    (file_path,),
                ).fetchone()
                if existing:
                    doc_id = int(existing["id"])
                    conn.execute(
                        """
                        UPDATE documents
                        SET filename = ?, mtime = ?, file_size = ?, extension = ?
                        WHERE id = ?
                        """,
                        (filename, mtime, file_size, extension, doc_id),
                    )
                    conn.execute("DELETE FROM chunks WHERE document_id = ?", (doc_id,))
                else:
                    cursor = conn.execute(
                        """
                        INSERT INTO documents (file_path, filename, mtime, file_size, extension)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (file_path, filename, mtime, file_size, extension),
                    )
                    doc_id = int(cursor.lastrowid)

                rows = [
                    (
                        doc_id,
                        chunk.chunk_index,
                        chunk.page_number,
                        chunk.text,
                        json.dumps(list(vec)),
                        json.dumps(chunk.metadata),
                    )
                    for chunk, vec in zip(chunks, embeddings)
                ]
                conn.executemany(
                    """
                    INSERT INTO chunks
                        (document_id, chunk_index, page_number, text, embedding, metadata)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
                conn.commit()
                return doc_id
        except sqlite3.Error as exc:
            raise IndexError(f"Failed to store document '{filename}': {exc}") from exc

    def list_documents(self) -> list[IndexedDocument]:
        """Return all indexed documents with their chunk counts."""
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT d.id, d.file_path, d.filename, d.mtime, d.file_size,
                           d.extension, COUNT(c.id) AS chunk_count
                    FROM documents d
                    LEFT JOIN chunks c ON c.document_id = d.id
                    GROUP BY d.id
                    ORDER BY d.filename ASC
                    """
                ).fetchall()
        except sqlite3.Error as exc:
            raise IndexError(f"Failed to list documents: {exc}") from exc

        return [
            IndexedDocument(
                id=int(r["id"]),
                file_path=r["file_path"],
                filename=r["filename"],
                mtime=float(r["mtime"]),
                file_size=int(r["file_size"]),
                extension=r["extension"],
                chunk_count=int(r["chunk_count"]),
            )
            for r in rows
        ]

    def get_document_by_path(self, file_path: str) -> IndexedDocument | None:
        for doc in self.list_documents():
            if doc.file_path == file_path:
                return doc
        return None

    def remove_document(self, doc_id: int) -> None:
        """Delete a document and its chunks from the index."""
        try:
            with self._connect() as conn:
                conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
                conn.commit()
        except sqlite3.Error as exc:
            raise IndexError(f"Failed to remove document id={doc_id}: {exc}") from exc

    def search(
        self,
        query_embedding: Sequence[float],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Return top-k chunks ranked by cosine similarity to `query_embedding`."""
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT c.id AS chunk_id, c.document_id, c.chunk_index,
                           c.page_number, c.text, c.embedding, c.metadata,
                           d.filename, d.file_path
                    FROM chunks c
                    JOIN documents d ON d.id = c.document_id
                    """
                ).fetchall()
        except sqlite3.Error as exc:
            raise IndexError(f"Failed to search document index: {exc}") from exc

        scored: list[dict[str, Any]] = []
        for r in rows:
            vec = json.loads(r["embedding"])
            score = _cosine_similarity(query_embedding, vec)
            scored.append(
                {
                    "chunk_id": int(r["chunk_id"]),
                    "document_id": int(r["document_id"]),
                    "chunk_index": int(r["chunk_index"]),
                    "filename": r["filename"],
                    "file_path": r["file_path"],
                    "page_number": r["page_number"],
                    "text": r["text"],
                    "score": score,
                    "metadata": json.loads(r["metadata"]),
                }
            )
        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[: max(0, top_k)]
