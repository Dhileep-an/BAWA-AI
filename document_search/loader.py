"""Document text extraction for BAWA Local Document Intelligence.

Supports PDF (pypdf), DOCX (python-docx), TXT, and Markdown (.md).
Never modifies original files. Handles corrupted, encrypted, empty,
and unsupported files gracefully.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


class DocumentLoadError(Exception):
    """Raised when a document cannot be read or is unsupported."""


@dataclass
class LoadedSegment:
    """A single extracted unit of text (e.g., one PDF page or a full text file)."""

    text: str
    file_path: str
    filename: str
    page_number: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def discover_files(folder: Path | str) -> list[Path]:
    """Return supported document paths inside a user-selected folder."""
    root = Path(folder)
    if not root.exists() or not root.is_dir():
        raise DocumentLoadError(f"Folder not found: {root}")
    files = [
        p for p in sorted(root.rglob("*"))
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return files


def _base_metadata(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "file_size": stat.st_size,
        "mtime": stat.st_mtime,
        "extension": path.suffix.lower(),
    }


def _load_pdf(path: Path, meta: dict[str, Any]) -> list[LoadedSegment]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise DocumentLoadError("pypdf is not installed.") from exc

    try:
        reader = PdfReader(str(path))
    except Exception as exc:
        raise DocumentLoadError(f"Corrupted or unreadable PDF '{path.name}': {exc}") from exc

    if reader.is_encrypted:
        raise DocumentLoadError(f"PDF '{path.name}' is encrypted and cannot be indexed.")

    segments: list[LoadedSegment] = []
    page_count = len(reader.pages)
    for idx, page in enumerate(reader.pages, start=1):
        try:
            text = (page.extract_text() or "").strip()
        except Exception:
            text = ""
        if text:
            seg_meta = {**meta, "page_count": page_count}
            segments.append(
                LoadedSegment(
                    text=text,
                    file_path=str(path.resolve()),
                    filename=path.name,
                    page_number=idx,
                    metadata=seg_meta,
                )
            )
    if not segments:
        raise DocumentLoadError(f"PDF '{path.name}' contains no extractable text.")
    return segments


def _load_docx(path: Path, meta: dict[str, Any]) -> list[LoadedSegment]:
    try:
        import docx
    except ImportError as exc:
        raise DocumentLoadError("python-docx is not installed.") from exc

    try:
        doc = docx.Document(str(path))
    except Exception as exc:
        raise DocumentLoadError(f"Corrupted or unreadable DOCX '{path.name}': {exc}") from exc

    parts: list[str] = []
    for para in doc.paragraphs:
        if para.text.strip():
            parts.append(para.text.strip())
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            if row_text:
                parts.append(row_text)

    full_text = "\n".join(parts).strip()
    if not full_text:
        raise DocumentLoadError(f"DOCX '{path.name}' contains no extractable text.")
    return [
        LoadedSegment(
            text=full_text,
            file_path=str(path.resolve()),
            filename=path.name,
            page_number=None,
            metadata=meta,
        )
    ]


def _load_text(path: Path, meta: dict[str, Any]) -> list[LoadedSegment]:
    try:
        text = path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError as exc:
        raise DocumentLoadError(f"Failed to read '{path.name}': {exc}") from exc

    if not text:
        raise DocumentLoadError(f"File '{path.name}' is empty.")
    return [
        LoadedSegment(
            text=text,
            file_path=str(path.resolve()),
            filename=path.name,
            page_number=None,
            metadata=meta,
        )
    ]


def load_document(file_path: Path | str) -> list[LoadedSegment]:
    """Load and extract readable text segments from a supported document."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise DocumentLoadError(f"File not found: {path}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise DocumentLoadError(f"Unsupported file format '{ext}' for '{path.name}'.")

    meta = _base_metadata(path)
    if ext == ".pdf":
        return _load_pdf(path, meta)
    if ext == ".docx":
        return _load_docx(path, meta)
    return _load_text(path, meta)
