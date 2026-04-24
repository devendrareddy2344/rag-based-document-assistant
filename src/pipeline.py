"""
pipeline.py — Orchestrates the full RAG pipeline.

Ties together Embedder, VectorStore (FAISS), and AnswerGenerator
into a single clean interface for the CLI, FastAPI, and Streamlit UI.
"""

from __future__ import annotations

from typing import Any

from src.config import DATA_DIR, TOP_K
from src.embedder import Embedder
from src.generator import AnswerGenerator
from src.ingestion import load_and_chunk_directory, Chunk
from src.vectorstore import VectorStore


class RAGPipeline:
    """
    End-to-end Retrieval-Augmented Generation pipeline.

    Usage
    -----
    # Indexing (run once or when documents change)
    pipeline = RAGPipeline()
    pipeline.index(data_dir="./data")

    # Querying (run anytime after indexing)
    pipeline = RAGPipeline()           # loads persisted DB
    result = pipeline.query("What is quantum entanglement?")
    print(result["answer"])
    """

    def __init__(
        self,
        top_k: int = TOP_K,
    ) -> None:
        self._top_k = top_k
        self._embedder = Embedder()
        self._store = VectorStore()
        self._generator = AnswerGenerator()

    # ─── Indexing step ────────────────────────────────────────

    def index(
        self,
        data_dir: str = DATA_DIR,
        force: bool = False,
    ) -> dict[str, int]:
        """
        Load, chunk, embed, and store all documents from data_dir.

        Parameters
        ----------
        data_dir : str
            Path to the folder containing documents.
        force : bool
            If True, clear the existing collection and re-index from scratch.

        Returns
        -------
        dict with keys: files_found, chunks_created, chunks_stored
        """
        if force:
            print("[Pipeline] Force flag set — clearing existing index.")
            self._store.reset()
        elif not self._store.is_empty():
            count = self._store.count()
            print(
                f"[Pipeline] Index already contains {count} chunks. "
                "Skipping re-indexing. Use --force to rebuild."
            )
            return {"files_found": 0, "chunks_created": 0, "chunks_stored": count}

        print(f"[Pipeline] Loading documents from: {data_dir}")
        chunks: list[Chunk] = load_and_chunk_directory(data_dir)

        # Count distinct source files
        sources = {c.source for c in chunks}
        print(
            f"[Pipeline] Loaded {len(sources)} file(s), "
            f"created {len(chunks)} chunks."
        )

        print("[Pipeline] Embedding chunks (batched) ...")
        embeddings = self._embedder.embed_chunks(chunks, show_progress=True)

        print("[Pipeline] Storing embeddings in FAISS ...")
        self._store.add_chunks(chunks, embeddings)

        final_count = self._store.count()
        print(f"[Pipeline] Indexing complete. {final_count} chunks stored.")

        return {
            "files_found": len(sources),
            "chunks_created": len(chunks),
            "chunks_stored": final_count,
        }

    # ─── Query step ───────────────────────────────────────────

    def query(
        self,
        question: str,
        top_k: int | None = None,
    ) -> dict[str, Any]:
        """
        Answer a natural language question using the indexed documents.

        Parameters
        ----------
        question : str
            The user's question.
        top_k : int, optional
            Number of chunks to retrieve. Defaults to pipeline's top_k.

        Returns
        -------
        dict with keys:
            answer          : str
            sources         : list[dict]  — [{file, page, score}, ...]
            retrieved_chunks: list[dict]  — full chunk details for display
            model           : str
        """
        if self._store.is_empty():
            raise RuntimeError(
                "Vector store is empty. Run the indexing step first:\n"
                "  python index.py"
            )

        k = top_k or self._top_k

        # 1. Embed the query
        print(f"[Pipeline] Embedding query: '{question[:50]}...'")
        query_vec = self._embedder.embed_query(question)

        # 2. Retrieve top-k similar chunks
        print(f"[Pipeline] Performing semantic retrieval (top_k={k})...")
        retrieved = self._store.query(query_vec, top_k=k)
        print(f"[Pipeline] ✔ Retrieved {len(retrieved)} relevant chunks.")

        # 3. Generate grounded answer
        print("[Pipeline] Passing context to generator...")
        result = self._generator.generate(question, retrieved)
        result["retrieved_chunks"] = retrieved

        return result

    # ─── Info ─────────────────────────────────────────────────

    def stats(self) -> dict[str, Any]:
        """Return pipeline status information."""
        return {
            "indexed_chunks": self._store.count(),
            "embedding_model": self._embedder.model_name,
            "llm_model": self._generator._model,
            "top_k": self._top_k,
            "vector_db_path": str(self._store._dir),
        }
