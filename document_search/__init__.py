"""BAWA Local Document Intelligence package.

Fully offline document loading, chunking, embedding, SQLite vector search,
and retrieval-augmented generation (RAG) using local Ollama models.
"""

from .chunker import Chunk, chunk_segments
from .embeddings import DEFAULT_EMBED_MODEL, EmbeddingClient, EmbeddingError
from .index import DocumentIndex, IndexError
from .loader import DocumentLoadError, LoadedSegment, SUPPORTED_EXTENSIONS, discover_files, load_document
from .rag import DocumentRAG, format_citations
from .retriever import DocumentRetriever, SearchResult

__all__ = [
    "Chunk",
    "DEFAULT_EMBED_MODEL",
    "DocumentIndex",
    "DocumentLoadError",
    "DocumentRAG",
    "DocumentRetriever",
    "EmbeddingClient",
    "EmbeddingError",
    "IndexError",
    "LoadedSegment",
    "SUPPORTED_EXTENSIONS",
    "SearchResult",
    "chunk_segments",
    "discover_files",
    "format_citations",
    "load_document",
]
