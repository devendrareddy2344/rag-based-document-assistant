"""
embedder.py — Local HuggingFace embedding wrapper.

This uses the local CPU computation for document indexing.

Model default: sentence-transformers/all-MiniLM-L6-v2
  • 384-dimensional embeddings
"""

from __future__ import annotations

from typing import Sequence
import numpy as np

from sentence_transformers import SentenceTransformer
from src.config import EMBEDDING_MODEL
from src.ingestion import Chunk


class Embedder:
    """Wraps SentenceTransformer for local embedding."""

    def __init__(self, model_name: str = EMBEDDING_MODEL) -> None:
        self.model_name = model_name
        print(f"[Embedder] Loading local embedding model: {model_name}...")
        self.model = SentenceTransformer(model_name)
        
        # Try to infer dimension from model, fallback to 384 for MiniLM
        try:
            self.dimension: int = self.model.get_sentence_embedding_dimension()
        except Exception:
            self.dimension = 384
            
        print(f"[Embedder] Local embedding connected: {model_name} (Dimension: {self.dimension})")

    # ─── Public methods ───────────────────────────────────────

    def embed_texts(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
        show_progress: bool = True,
    ) -> np.ndarray:
        """
        Embed a list of strings locally.

        Returns
        -------
        np.ndarray of shape (len(texts), self.dimension)
        """
        texts_list = list(texts)
        if not texts_list:
            return np.empty((0, self.dimension), dtype=np.float32)

        # encode() returns a numpy array or tensor depending on convert_to_tensor
        embeddings = self.model.encode(
            texts_list,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True
        )

        # Convert to numpy and normalize for cosine similarity over inner-product
        vectors = np.array(embeddings, dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1 # avoid div by zero
        vectors_normalized = vectors / norms
        
        return vectors_normalized

    def embed_chunks(
        self,
        chunks: Sequence[Chunk],
        batch_size: int = 32,
        show_progress: bool = True,
    ) -> np.ndarray:
        """Convenience wrapper that extracts text from Chunk objects."""
        texts = [c.text for c in chunks]
        return self.embed_texts(texts, batch_size=batch_size, show_progress=show_progress)

    def embed_query(self, query: str) -> np.ndarray:
        """
        Embed a single query string.
        Returns shape (dimension,) — a 1-D vector.
        """
        vector_2d = self.embed_texts([query], show_progress=False)
        return vector_2d[0]
