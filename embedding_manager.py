"""Step 3: turn text into vectors (embeddings) with Google's embedding model.

An embedding is a list of numbers capturing the *meaning* of a text. Texts with similar
meaning get similar vectors, which is what makes semantic search possible.
"""
import time
from typing import List, Optional

from langchain_core.embeddings import Embeddings

from src.config import Settings, get_settings, require_api_key
from src.exceptions import (APIUnavailableError, EmbeddingError, InvalidConfigError,
                            translate_api_error)


class SafeEmbeddings(Embeddings):
    """Wraps any LangChain embeddings object to add batching, retries and clean errors."""

    def __init__(self, inner: Embeddings, batch_size: int = 50,
                 max_attempts: int = 3, retry_delay: float = 2.0):
        self._inner = inner
        self._batch_size = batch_size
        self._max_attempts = max_attempts
        self._retry_delay = retry_delay

    def _call(self, func, *args):
        for attempt in range(1, self._max_attempts + 1):
            try:
                return func(*args)
            except Exception as exc:
                error = translate_api_error(exc, EmbeddingError, "Embedding generation failed")
                # Only temporary problems (rate limit / network) are worth retrying.
                if isinstance(error, APIUnavailableError) and attempt < self._max_attempts:
                    time.sleep(self._retry_delay * attempt)
                    continue
                raise error from exc

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        vectors: List[List[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start:start + self._batch_size]
            vectors.extend(self._call(self._inner.embed_documents, batch))
        return vectors

    def embed_query(self, text: str) -> List[float]:
        return self._call(self._inner.embed_query, text)


def get_embeddings(settings: Optional[Settings] = None) -> SafeEmbeddings:
    """Build the Gemini embedding model (requires GOOGLE_API_KEY)."""
    settings = settings or get_settings()
    api_key = require_api_key(settings)
    try:
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
    except ImportError as exc:
        raise InvalidConfigError(
            "langchain-google-genai is not installed. Run: pip install -r requirements.txt"
        ) from exc
    inner = GoogleGenerativeAIEmbeddings(model=settings.embedding_model, google_api_key=api_key)
    return SafeEmbeddings(inner)
