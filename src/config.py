"""Central configuration loaded from environment variables."""

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # Allows tests/imports before python-dotenv is installed
    load_dotenv = None

BASE_DIR = Path(__file__).resolve().parent.parent

if load_dotenv is not None:
    load_dotenv(BASE_DIR / ".env")

# Storage paths
UPLOAD_DIR = BASE_DIR / os.getenv("UPLOAD_DIR", "data/uploads")
CHROMA_PERSIST_DIR = BASE_DIR / os.getenv("CHROMA_PERSIST_DIR", "data/chroma_db")
DEFAULT_CHROMA_COLLECTION = "pdf_chunks"
CHROMA_COLLECTION_NAME = os.getenv(
    "CHROMA_COLLECTION_NAME", DEFAULT_CHROMA_COLLECTION
)

# Model settings
DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-2.5-flash")

# Text chunking defaults
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


def get_gemini_api_key() -> str:
    """Return the Gemini API key from environment variables without logging it."""
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
    return api_key.strip()
