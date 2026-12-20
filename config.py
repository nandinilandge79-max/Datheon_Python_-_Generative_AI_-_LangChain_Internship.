"""Central configuration: paths, constants and settings read from the environment."""
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

from src.exceptions import MissingAPIKeyError

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")  # loads GOOGLE_API_KEY etc. from .env (never hardcode keys)

DATA_DIR = BASE_DIR / "data"                # uploaded files are saved here
VECTORSTORE_DIR = BASE_DIR / "vectorstore"  # ChromaDB persists here
ALLOWED_EXTENSIONS = {".pdf", ".txt"}

# The exact sentence the model must use when the documents don't contain the answer.
NOT_FOUND_MESSAGE = "I could not find this information in the uploaded documents."

_PLACEHOLDER_KEYS = {"", "your_api_key_here"}


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


def _float_env(name: str) -> Optional[float]:
    raw = os.getenv(name, "").strip()
    try:
        return float(raw) if raw else None
    except ValueError:
        return None


@dataclass(frozen=True)
class Settings:
    google_api_key: str = ""
    llm_model: str = "gemini-2.5-flash"
    embedding_model: str = "models/gemini-embedding-001"
    chunk_size: int = 1000
    chunk_overlap: int = 200
    top_k: int = 4
    collection_name: str = "rag_documents"
    vectorstore_dir: Path = VECTORSTORE_DIR
    data_dir: Path = DATA_DIR
    # Optional: drop retrieved chunks whose cosine distance is above this value.
    max_distance: Optional[float] = None


def get_settings() -> Settings:
    """Read settings from environment variables (re-read on every call)."""
    return Settings(
        google_api_key=os.getenv("GOOGLE_API_KEY", "").strip(),
        llm_model=os.getenv("GEMINI_LLM_MODEL", "gemini-2.5-flash"),
        embedding_model=os.getenv("GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-001"),
        chunk_size=_int_env("CHUNK_SIZE", 1000),
        chunk_overlap=_int_env("CHUNK_OVERLAP", 200),
        top_k=_int_env("TOP_K", 4),
        max_distance=_float_env("MAX_DISTANCE"),
    )


def require_api_key(settings: Optional[Settings] = None) -> str:
    """Return the API key or raise a clear error if it is missing."""
    settings = settings or get_settings()
    if settings.google_api_key in _PLACEHOLDER_KEYS:
        raise MissingAPIKeyError(
            "GOOGLE_API_KEY is not set. Copy .env.example to .env and add your Gemini API key."
        )
    return settings.google_api_key
