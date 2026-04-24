"""
api.py — FastAPI backend for the RAG Document Q&A Bot.

Endpoints:
  GET  /health          Health check + index stats
  GET  /stats           Detailed pipeline statistics
  POST /upload          Upload a document file; auto-indexes it
  POST /query           Ask a question, get grounded answer + sources
  POST /index           Re-index all documents in ./data
  DELETE /reset         Clear the entire vector index

Run with:
  uvicorn api:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import shutil
import threading
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.config import DATA_DIR, TOP_K, validate_config
from src.pipeline import RAGPipeline

# ─── App setup ────────────────────────────────────────────────
app = FastAPI(
    title="RAG Document Q&A Bot API",
    description="Retrieval-Augmented Generation pipeline — HuggingFace + FAISS + OpenRouter",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tightened in production
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Singleton pipeline (loaded once at startup) ──────────────
_pipeline: RAGPipeline | None = None
_pipeline_lock = threading.Lock()
_index_in_progress = False


def get_pipeline() -> RAGPipeline:
    global _pipeline
    if _pipeline is None:
        with _pipeline_lock:
            if _pipeline is None:
                _pipeline = RAGPipeline()
    return _pipeline


# ─── Allowed file extensions ──────────────────────────────────
ALLOWED_EXTENSIONS = {".pdf", ".txt", ".docx"}
MAX_FILE_SIZE_MB = 50


# ─── Pydantic schemas ─────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000, description="User question")
    top_k: int = Field(default=TOP_K, ge=1, le=20, description="Chunks to retrieve")


class SourceItem(BaseModel):
    file: str
    page: str
    score: float


class ChunkItem(BaseModel):
    text: str
    source: str
    page: str
    score: float


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceItem]
    retrieved_chunks: list[ChunkItem]
    model: str
    question: str


class UploadResponse(BaseModel):
    filename: str
    saved_path: str
    chunks_added: int
    total_chunks: int
    message: str


class StatsResponse(BaseModel):
    indexed_chunks: int
    embedding_model: str
    llm_model: str
    top_k: int
    vector_db_path: str
    status: str


class IndexResponse(BaseModel):
    files_found: int
    chunks_created: int
    chunks_stored: int
    message: str


# ─── Startup ──────────────────────────────────────────────────

@app.on_event("startup")
async def startup_event() -> None:
    """Pre-warm the pipeline on startup (loads embedding model)."""
    try:
        validate_config()
    except EnvironmentError as e:
        print(f"[API WARNING] {e}")
    # Load pipeline eagerly (downloads model if needed)
    get_pipeline()
    print("[API] Pipeline ready.")


# ─── Routes ───────────────────────────────────────────────────

@app.get("/health", tags=["System"])
async def health() -> dict[str, Any]:
    """Health check — returns index status."""
    pipeline = get_pipeline()
    count = pipeline._store.count()
    return {
        "status": "ok",
        "indexed_chunks": count,
        "index_ready": count > 0,
    }


@app.get("/stats", response_model=StatsResponse, tags=["System"])
async def stats() -> StatsResponse:
    """Detailed pipeline statistics."""
    pipeline = get_pipeline()
    s = pipeline.stats()
    return StatsResponse(
        indexed_chunks=s["indexed_chunks"],
        embedding_model=s["embedding_model"],
        llm_model=s["llm_model"],
        top_k=s["top_k"],
        vector_db_path=str(s["vector_db_path"]),
        status="ready" if s["indexed_chunks"] > 0 else "empty — run /index first",
    )


@app.post("/upload", response_model=UploadResponse, tags=["Documents"])
async def upload_documents(files: list[UploadFile] = File(...)) -> UploadResponse:
    """
    Upload one or multiple PDF, TXT, or DOCX files.
    Files are saved to ./data and immediately indexed (incrementally).
    """
    global _index_in_progress
    from src.ingestion import load_and_chunk_file
    pipeline = get_pipeline()

    data_path = Path(DATA_DIR)
    data_path.mkdir(parents=True, exist_ok=True)

    saved_filenames = []
    total_added = 0
    before_count = pipeline._store.count()

    for file in files:
        # ── Validate extension ──────────────────────────────────
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail=f"Unsupported file type '{suffix}' for file '{file.filename}'. Allowed: {ALLOWED_EXTENSIONS}",
            )

        # ── Validate size ───────────────────────────────────────
        contents = await file.read()
        if len(contents) > MAX_FILE_SIZE_MB * 1024 * 1024:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"File '{file.filename}' exceeds {MAX_FILE_SIZE_MB} MB limit.",
            )

        # ── Save to data dir ────────────────────────────────────
        dest = data_path / (file.filename or "uploaded_file")

        # Avoid overwriting — suffix with counter if duplicate
        counter = 1
        base_stem = dest.stem
        while dest.exists():
            dest = data_path / f"{base_stem}_{counter}{suffix}"
            counter += 1

        dest.write_bytes(contents)
        saved_filenames.append(dest.name)

        # ── Incrementally index the new file ─────────────────────
        try:
            chunks = load_and_chunk_file(dest)
            if chunks:
                embeddings = pipeline._embedder.embed_chunks(chunks, show_progress=False)
                pipeline._store.add_chunks(chunks, embeddings)
                total_added += len(chunks)
        except Exception as exc:
            # Clean up saved file if indexing fails
            dest.unlink(missing_ok=True)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Indexing failed for '{file.filename}': {exc}",
            )

    after_count = pipeline._store.count()

    return UploadResponse(
        filename=", ".join(saved_filenames),
        saved_path=str(data_path),
        chunks_added=total_added,
        total_chunks=after_count,
        message=f"✔ {len(saved_filenames)} file(s) uploaded and indexed. {total_added} chunks added.",
    )


@app.post("/query", response_model=QueryResponse, tags=["QA"])
async def query_documents(req: QueryRequest) -> QueryResponse:
    """
    Ask a question. Returns a grounded answer with source citations.
    The model will decline to answer if the answer is not in the documents.
    """
    pipeline = get_pipeline()

    if pipeline._store.is_empty():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "No documents have been indexed yet. "
                "Upload documents via POST /upload or run POST /index first."
            ),
        )

    try:
        result = pipeline.query(req.question, top_k=req.top_k)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        )

    return QueryResponse(
        answer=result["answer"],
        sources=[SourceItem(**s) for s in result["sources"]],
        retrieved_chunks=[
            ChunkItem(
                text=c["text"],
                source=c["source"],
                page=c["page"],
                score=c["score"],
            )
            for c in result["retrieved_chunks"]
        ],
        model=result["model"],
        question=req.question,
    )


@app.post("/index", response_model=IndexResponse, tags=["Documents"])
async def index_all(force: bool = False) -> IndexResponse:
    """
    Re-index all documents currently in the ./data directory.
    Set force=true to clear and rebuild the entire index.
    """
    pipeline = get_pipeline()
    try:
        result = pipeline.index(data_dir=DATA_DIR, force=force)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    return IndexResponse(
        files_found=result["files_found"],
        chunks_created=result["chunks_created"],
        chunks_stored=result["chunks_stored"],
        message=(
            f"Indexed {result['files_found']} file(s), "
            f"{result['chunks_stored']} total chunks in vector store."
        ),
    )


@app.delete("/reset", tags=["System"])
async def reset_index() -> dict[str, str]:
    """Clear the entire vector index. Documents in ./data are NOT deleted."""
    pipeline = get_pipeline()
    pipeline._store.reset()
    return {"message": "Vector index cleared. Re-index with POST /index."}
