"""
ingestion.py — Document loading and text chunking.

Supports:
  • PDF  — via PyMuPDF (fitz), strips headers/footers heuristically
  • DOCX — via python-docx, paragraph-aware extraction
  • TXT  — plain UTF-8 read

Chunking strategy: Recursive character split with overlap.
  Rationale: Balances chunk cohesion with boundary safety. Pure fixed-size
  splitting can split mid-sentence; sentence-based is costly on long docs.
  Recursive splitting respects paragraph → sentence → word hierarchy,
  giving semantically cleaner chunks without heavy NLP overhead.
"""

from __future__ import annotations

import re
import os
from pathlib import Path
from typing import Generator

from src.config import CHUNK_SIZE, CHUNK_OVERLAP, MIN_CHUNK_LENGTH


# ─── Data model ───────────────────────────────────────────────

class Chunk:
    """A piece of text extracted from a document with provenance metadata."""

    __slots__ = ("text", "source", "page", "chunk_index")

    def __init__(
        self,
        text: str,
        source: str,
        page: int | str,
        chunk_index: int,
    ) -> None:
        self.text = text
        self.source = source          # original filename
        self.page = page              # page number or section label
        self.chunk_index = chunk_index

    def metadata(self) -> dict:
        return {
            "source": self.source,
            "page": str(self.page),
            "chunk_index": self.chunk_index,
        }

    def __repr__(self) -> str:
        return (
            f"Chunk(source={self.source!r}, page={self.page}, "
            f"idx={self.chunk_index}, len={len(self.text)})"
        )


# ─── File readers ─────────────────────────────────────────────

def _read_pdf(path: Path) -> list[tuple[str, int]]:
    """Return list of (page_text, page_number) tuples from a PDF."""
    try:
        import fitz  # PyMuPDF
    except ImportError as e:
        raise ImportError("Install PyMuPDF: pip install PyMuPDF") from e

    pages: list[tuple[str, int]] = []
    with fitz.open(str(path)) as doc:
        for page_num, page in enumerate(doc, start=1):
            raw_text = page.get_text("text")
            # Heuristic header/footer removal: drop lines < 5 chars at
            # very top and bottom of page layout
            lines = raw_text.split("\n")
            cleaned = [
                ln for ln in lines
                if len(ln.strip()) > 4 or not ln.strip().isdigit()
            ]
            text = "\n".join(cleaned).strip()
            if text:
                pages.append((text, page_num))
    return pages


def _read_docx(path: Path) -> list[tuple[str, int]]:
    """Return list of (para_text, para_index) tuples from a DOCX."""
    try:
        import docx
    except ImportError as e:
        raise ImportError("Install python-docx: pip install python-docx") from e

    document = docx.Document(str(path))
    # Group paragraphs into virtual "pages" of ~400 words each
    result: list[tuple[str, int]] = []
    buffer: list[str] = []
    page_num = 1
    word_count = 0

    for para in document.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        buffer.append(text)
        word_count += len(text.split())
        if word_count >= 400:
            result.append(("\n".join(buffer), page_num))
            buffer = []
            word_count = 0
            page_num += 1

    if buffer:
        result.append(("\n".join(buffer), page_num))

    return result


def _read_txt(path: Path) -> list[tuple[str, int]]:
    """Return list of (section_text, chunk_num) from a plain-text file."""
    text = path.read_text(encoding="utf-8", errors="replace")
    # Split on double newlines (paragraph boundaries) for natural sections
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]

    result: list[tuple[str, int]] = []
    buffer: list[str] = []
    section = 1
    word_count = 0

    for para in paragraphs:
        buffer.append(para)
        word_count += len(para.split())
        if word_count >= 400:
            result.append(("\n\n".join(buffer), section))
            buffer = []
            word_count = 0
            section += 1

    if buffer:
        result.append(("\n\n".join(buffer), section))

    return result


# ─── Recursive character splitter ─────────────────────────────

_SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""]


def _recursive_split(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    separators: list[str] | None = None,
) -> list[str]:
    """
    Recursively split text using a hierarchy of separators.
    Falls back to finer-grained splits only when necessary.
    Adds overlap by re-including tail of the previous chunk.
    """
    if separators is None:
        separators = _SEPARATORS

    if len(text) <= chunk_size:
        return [text] if len(text) >= MIN_CHUNK_LENGTH else []

    sep = ""
    for candidate in separators:
        if candidate in text:
            sep = candidate
            break

    splits = text.split(sep) if sep else list(text)
    chunks: list[str] = []
    current = ""

    for part in splits:
        piece = part + sep if sep else part
        if len(current) + len(piece) <= chunk_size:
            current += piece
        else:
            if current and len(current) >= MIN_CHUNK_LENGTH:
                chunks.append(current.strip())
            # Start new chunk with overlap from the end of the previous
            overlap_text = current[-chunk_overlap:] if chunk_overlap else ""
            current = overlap_text + piece

    if current and len(current) >= MIN_CHUNK_LENGTH:
        chunks.append(current.strip())

    # Recursively split any chunks that are still too large
    final: list[str] = []
    next_seps = separators[separators.index(sep) + 1:] if sep in separators else []
    for chunk in chunks:
        if len(chunk) > chunk_size and next_seps:
            final.extend(_recursive_split(chunk, chunk_size, chunk_overlap, next_seps))
        else:
            final.append(chunk)

    return final


# ─── Public API ───────────────────────────────────────────────

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


def load_and_chunk_file(
    path: Path,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Chunk]:
    """Load a single document file and return all its chunks."""
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {ext}")

    readers = {".pdf": _read_pdf, ".docx": _read_docx, ".txt": _read_txt}
    pages = readers[ext](path)

    chunks: list[Chunk] = []
    global_idx = 0

    for page_text, page_num in pages:
        raw_chunks = _recursive_split(page_text, chunk_size, chunk_overlap)
        for raw in raw_chunks:
            chunks.append(
                Chunk(
                    text=raw,
                    source=path.name,
                    page=page_num,
                    chunk_index=global_idx,
                )
            )
            global_idx += 1

    return chunks


def load_and_chunk_directory(
    data_dir: str | Path,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Chunk]:
    """Recursively load all supported documents from a directory."""
    data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(f"Data directory not found: {data_path}")

    all_chunks: list[Chunk] = []
    found_files: list[Path] = []

    for ext in SUPPORTED_EXTENSIONS:
        found_files.extend(sorted(data_path.rglob(f"*{ext}")))

    if not found_files:
        raise FileNotFoundError(
            f"No supported documents found in {data_path}. "
            f"Supported: {SUPPORTED_EXTENSIONS}"
        )

    for file_path in found_files:
        file_chunks = load_and_chunk_file(file_path, chunk_size, chunk_overlap)
        all_chunks.extend(file_chunks)

    return all_chunks


def iter_document_files(data_dir: str | Path) -> Generator[Path, None, None]:
    """Yield all supported document paths from a directory."""
    data_path = Path(data_dir)
    for ext in SUPPORTED_EXTENSIONS:
        yield from sorted(data_path.rglob(f"*{ext}"))
