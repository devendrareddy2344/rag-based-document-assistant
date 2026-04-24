"""
vectorstore.py — FAISS-based persistence layer.

Uses FAISS (Facebook AI Similarity Search) for fast cosine-similarity search.
FAISS ships pre-built Windows/macOS/Linux wheels — no C++ compiler required.

Since FAISS only stores float32 vectors (not metadata), we maintain a JSON
sidecar file alongside the FAISS index to store chunk text and provenance.

Files written to CHROMA_DB_PATH directory:
  faiss.index        — the FAISS IndexFlatIP index (inner-product = cosine on L2-normalized vectors)
  metadata.json      — list of {text, source, page, chunk_index} dicts

FAISS was chosen because:
  • Pre-built wheels for Windows/macOS/Linux (no compiler needed)
  • Extremely fast similarity search (optimised C++ under the hood)
  • IndexFlatIP gives exact (brute-force) cosine search — no approximation error
  • Simple, stable API — backed by Meta AI Research
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.config import CHROMA_DB_PATH, TOP_K
from src.ingestion import Chunk

# Lazy import so we get a clean error message if faiss isn't installed
try:
    import faiss
except ImportError as exc:
    raise ImportError(
        "faiss-cpu is not installed.\n"
        "Run: pip install faiss-cpu"
    ) from exc

_INDEX_FILE = "faiss.index"
_META_FILE = "metadata.json"


class VectorStore:
    """
    FAISS-backed vector store with JSON metadata sidecar.

    Persists two files to disk so re-indexing is not required on restart:
      • faiss.index   — the FAISS index
      • metadata.json — chunk text + provenance
    """

    def __init__(self, persist_dir: str = CHROMA_DB_PATH) -> None:
        self._dir = Path(persist_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self._dir / _INDEX_FILE
        self._meta_path = self._dir / _META_FILE

        self._index: faiss.IndexFlatIP | None = None
        self._metadata: list[dict] = []  # parallel to index rows

        # Load from disk if a saved index exists
        if self._index_path.exists() and self._meta_path.exists():
            self._load()
        # Otherwise start with an empty (uninitialized) index

    # ─── Internal helpers ─────────────────────────────────────

    def _load(self) -> None:
        """Load FAISS index and metadata from disk."""
        self._index = faiss.read_index(str(self._index_path))
        with open(self._meta_path, "r", encoding="utf-8") as f:
            self._metadata = json.load(f)

    def _save(self) -> None:
        """Persist FAISS index and metadata to disk."""
        if self._index is not None:
            faiss.write_index(self._index, str(self._index_path))
        with open(self._meta_path, "w", encoding="utf-8") as f:
            json.dump(self._metadata, f, ensure_ascii=False, indent=2)

    def _ensure_index(self, dimension: int) -> None:
        """Create a new IndexFlatIP if none exists yet."""
        if self._index is None:
            # IndexFlatIP = brute-force inner-product search.
            # Since embeddings are L2-normalised, inner-product == cosine similarity.
            self._index = faiss.IndexFlatIP(dimension)

    # ─── Write operations ─────────────────────────────────────

    def add_chunks(
        self,
        chunks: Sequence[Chunk],
        embeddings: np.ndarray,
        batch_size: int = 512,
    ) -> None:
        """
        Add chunks and their L2-normalised embeddings to the FAISS index.
        Appends to any existing data (idempotency is managed at the pipeline level).
        """
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunks ({len(chunks)}) and embeddings ({len(embeddings)}) "
                "must have the same length."
            )

        vectors = embeddings.astype(np.float32)
        # Ensure unit-norm (should already be, but let's be safe)
        faiss.normalize_L2(vectors)

        self._ensure_index(dimension=vectors.shape[1])

        # Add in batches to avoid very large memory spikes
        for start in range(0, len(vectors), batch_size):
            end = start + batch_size
            self._index.add(vectors[start:end])  # type: ignore[union-attr]

        # Append metadata in the same order
        for chunk in chunks:
            self._metadata.append(
                {
                    "text": chunk.text,
                    "source": chunk.source,
                    "page": str(chunk.page),
                    "chunk_index": chunk.chunk_index,
                }
            )

        self._save()

    # ─── Read / retrieval ─────────────────────────────────────

    def query(
        self,
        query_embedding: np.ndarray,
        top_k: int = TOP_K,
    ) -> list[dict[str, Any]]:
        """
        Return the top-k most similar chunks via inner-product search.

        Returns a list of dicts:
            {
                "text":        str,
                "source":      str,
                "page":        str,
                "chunk_index": int,
                "score":       float,   # cosine similarity (0–1)
            }
        """
        if self._index is None or self._index.ntotal == 0:
            return []

        vec = query_embedding.astype(np.float32).reshape(1, -1)
        faiss.normalize_L2(vec)

        k = min(top_k, self._index.ntotal)
        scores, indices = self._index.search(vec, k)  # type: ignore[union-attr]

        hits: list[dict[str, Any]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:  # FAISS returns -1 for padding when ntotal < k
                continue
            meta = self._metadata[int(idx)]
            hits.append(
                {
                    "text": meta["text"],
                    "source": meta["source"],
                    "page": meta["page"],
                    "chunk_index": meta["chunk_index"],
                    "score": round(float(score), 4),
                }
            )

        return hits

    # ─── Utility ──────────────────────────────────────────────

    def count(self) -> int:
        """Return the number of stored vectors."""
        if self._index is None:
            return 0
        return int(self._index.ntotal)

    def is_empty(self) -> bool:
        return self.count() == 0

    def reset(self) -> None:
        """Delete the persisted index and start fresh."""
        self._index = None
        self._metadata = []
        if self._index_path.exists():
            self._index_path.unlink()
        if self._meta_path.exists():
            self._meta_path.unlink()

    def __repr__(self) -> str:
        return (
            f"VectorStore(backend=FAISS, count={self.count()}, "
            f"path={str(self._dir)!r})"
        )
