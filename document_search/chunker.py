"""Text chunking with overlap and word-boundary preservation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from .loader import LoadedSegment

DEFAULT_CHUNK_SIZE = 700
DEFAULT_CHUNK_OVERLAP = 100


@dataclass
class Chunk:
    """An overlapping text chunk ready for embedding and indexing."""

    chunk_index: int
    text: str
    file_path: str
    filename: str
    page_number: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    length = len(cleaned)

    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            # Prefer breaking at a whitespace boundary in the last 30% of the chunk
            boundary = cleaned.rfind(" ", start + int(chunk_size * 0.7), end)
            if boundary > start:
                end = boundary

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= length:
            break

        next_start = max(end - overlap, start + 1)
        if next_start > 0 and next_start < length and cleaned[next_start - 1] != " ":
            word_start = cleaned.find(" ", next_start, end)
            if word_start != -1 and word_start + 1 < end:
                next_start = word_start + 1
        start = next_start

    return chunks


def chunk_segments(
    segments: Sequence[LoadedSegment],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Chunk]:
    """Split loaded document segments into overlapping word-safe chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    result: list[Chunk] = []
    chunk_idx = 0
    for seg in segments:
        for piece in _split_text(seg.text, chunk_size, overlap):
            result.append(
                Chunk(
                    chunk_index=chunk_idx,
                    text=piece,
                    file_path=seg.file_path,
                    filename=seg.filename,
                    page_number=seg.page_number,
                    metadata=dict(seg.metadata),
                )
            )
            chunk_idx += 1
    return result
