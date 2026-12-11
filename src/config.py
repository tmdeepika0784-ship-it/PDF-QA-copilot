"""Central configuration loaded from environment variables."""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load variables from .env into the environment (if present)
load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent

# Storage paths
UPLOAD_DIR = BASE_DIR / os.getenv("UPLOAD_DIR", "data/uploads")
CHROMA_PERSIST_DIR = BASE_DIR / os.getenv("CHROMA_PERSIST_DIR", "data/chroma_db")

# Model settings
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

# Text chunking defaults
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
