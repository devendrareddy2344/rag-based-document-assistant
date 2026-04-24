"""
config.py — Centralised configuration loaded from environment variables.

Architecture:
  Embeddings → Local CPU (sentence-transformers)
  Generation → Local Ollama (mistral:latest)
"""
import os
from pathlib import Path
from dotenv import load_dotenv

_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_ROOT / ".env", override=True)


# ─── Local Ollama LLM (PRIMARY — no API key needed) ──────────
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
OLLAMA_MODEL: str    = os.getenv("OLLAMA_MODEL", "mistral:latest")

# ─── HuggingFace — Fast Embeddings (Cloud API) ────────────────
HF_TOKEN: str = os.getenv("HF_TOKEN", "")
EMBEDDING_MODEL: str = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)

# ─── Vector Store (FAISS) ─────────────────────────────────────
CHROMA_DB_PATH: str = os.getenv("CHROMA_DB_PATH", str(_ROOT / "chroma_db"))

# ─── Chunking ─────────────────────────────────────────────────
CHUNK_SIZE:       int = 600
CHUNK_OVERLAP:    int = 120
MIN_CHUNK_LENGTH: int = 50

# ─── Retrieval ────────────────────────────────────────────────
TOP_K: int = int(os.getenv("TOP_K", "5"))

# ─── Documents ────────────────────────────────────────────────
DATA_DIR: str = os.getenv("DATA_DIR", str(_ROOT / "data"))


# ─── Validation ───────────────────────────────────────────────
def validate_config() -> None:
    """Check requirements before starting."""
    # Check Ollama
    import urllib.request, urllib.error
    url = OLLAMA_BASE_URL.replace("/v1", "")   # http://localhost:11434
    try:
        urllib.request.urlopen(url, timeout=3)
    except urllib.error.URLError:
        raise EnvironmentError(
            f"Cannot reach Ollama at {url}\n"
            "Make sure Ollama is open and running in the background."
        )
