"""High-level indexing, reindexing, and semantic search over local documents."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .chunker import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, chunk_segments
from .embeddings import EmbeddingClient, EmbeddingError
from .index import DocumentIndex, IndexError, IndexedDocument
from .loader import DocumentLoadError, discover_files, load_document


@dataclass
class SearchResult:
    """A single retrieved document passage with source metadata."""

    chunk_id: int
    document_id: int
    chunk_index: int
    filename: str
    file_path: str
    page_number: int | None
    text: str
    score: float

    def format_location(self) -> str:
        if self.page_number is not None:
            return f"{self.filename} (Page {self.page_number})"
        return self.filename


class DocumentRetriever:
    """Coordinates document loading, chunking, embeddings, and SQLite search."""

    def __init__(
        self,
        index: DocumentIndex | None = None,
        embeddings: EmbeddingClient | None = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> None:
        self.index = index or DocumentIndex()
        self.embeddings = embeddings or EmbeddingClient()
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def index_file(self, file_path: Path | str) -> tuple[bool, str]:
        """Index a single file. Returns (success, message)."""
        path = Path(file_path).resolve()
        try:
            segments = load_document(path)
            chunks = chunk_segments(segments, self.chunk_size, self.chunk_overlap)
            if not chunks:
                return False, f"Skipped '{path.name}': no chunks produced."
            vectors = self.embeddings.embed_batch([c.text for c in chunks])
            stat = path.stat()
            self.index.upsert_document(
                file_path=str(path),
                filename=path.name,
                mtime=stat.st_mtime,
                file_size=stat.st_size,
                extension=path.suffix.lower(),
                chunks=chunks,
                embeddings=vectors,
            )
            return True, f"Indexed '{path.name}' ({len(chunks)} chunks)."
        except (DocumentLoadError, EmbeddingError, IndexError, OSError) as exc:
            return False, f"Failed '{path.name}': {exc}"

    def index_files(
        self,
        paths: list[Path | str],
        on_progress: Callable[[str], None] | None = None,
    ) -> tuple[int, int, list[str]]:
        """Index multiple files. Returns (succeeded, failed, messages)."""
        ok = 0
        fail = 0
        messages: list[str] = []
        for p in paths:
            success, msg = self.index_file(p)
            messages.append(msg)
            if success:
                ok += 1
            else:
                fail += 1
            if on_progress:
                on_progress(msg)
        return ok, fail, messages

    def index_folder(
        self,
        folder: Path | str,
        on_progress: Callable[[str], None] | None = None,
    ) -> tuple[int, int, list[str]]:
        """Index all supported files in a user-selected folder."""
        files = discover_files(folder)
        if not files:
            return 0, 0, ["No supported documents (.pdf, .docx, .txt, .md) found in folder."]
        return self.index_files([str(f) for f in files], on_progress=on_progress)

    def reindex_modified(
        self,
        on_progress: Callable[[str], None] | None = None,
    ) -> tuple[int, int, list[str]]:
        """Reindex any indexed documents whose files have been modified on disk."""
        docs = self.index.list_documents()
        reindexed = 0
        skipped_or_failed = 0
        messages: list[str] = []

        for doc in docs:
            path = Path(doc.file_path)
            if not path.exists():
                msg = f"Missing file '{doc.filename}' (kept in index; remove manually if desired)."
                messages.append(msg)
                skipped_or_failed += 1
                if on_progress:
                    on_progress(msg)
                continue
            current_mtime = path.stat().st_mtime
            if current_mtime > doc.mtime:
                success, msg = self.index_file(path)
                messages.append(msg)
                if success:
                    reindexed += 1
                else:
                    skipped_or_failed += 1
                if on_progress:
                    on_progress(msg)
            else:
                msg = f"Up to date: '{doc.filename}'"
                messages.append(msg)
        return reindexed, skipped_or_failed, messages

    def list_documents(self) -> list[IndexedDocument]:
        return self.index.list_documents()

    def remove_document(self, doc_id: int) -> None:
        self.index.remove_document(doc_id)

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        """Search indexed documents semantically for `query`."""
        cleaned = (query or "").strip()
        if not cleaned:
            return []
        query_vec = self.embeddings.embed(cleaned)
        raw_results = self.index.search(query_vec, top_k=top_k)
        return [
            SearchResult(
                chunk_id=r["chunk_id"],
                document_id=r["document_id"],
                chunk_index=r["chunk_index"],
                filename=r["filename"],
                file_path=r["file_path"],
                page_number=r["page_number"],
                text=r["text"],
                score=r["score"],
            )
            for r in raw_results
        ]
