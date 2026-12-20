"""Step 4: store chunk vectors in ChromaDB (on disk) and search them.

ChromaDB is a vector database: it saves each chunk's text + vector + metadata and can
quickly find the vectors closest to a query vector. Data is persisted in ./vectorstore,
so restarting the app does not require re-embedding.
"""
from pathlib import Path
from typing import Dict, List, Tuple

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from src.exceptions import RAGError, VectorStoreError


class VectorStoreManager:
    def __init__(self, embeddings: Embeddings, persist_directory, collection_name: str = "rag_documents"):
        self._embeddings = embeddings
        self._persist_directory = Path(persist_directory)
        self._collection_name = collection_name
        self._store = self._create_store()

    def _create_store(self) -> Chroma:
        try:
            self._persist_directory.mkdir(parents=True, exist_ok=True)
            return Chroma(
                collection_name=self._collection_name,
                embedding_function=self._embeddings,
                persist_directory=str(self._persist_directory),
                collection_metadata={"hnsw:space": "cosine"},  # distance = 1 - cosine similarity
            )
        except Exception as exc:
            raise VectorStoreError(f"Could not open the vector database: {exc}") from exc

    def has_document(self, file_hash: str) -> bool:
        """True if a file with this fingerprint is already stored (avoids re-embedding)."""
        try:
            return bool(self._store.get(where={"file_hash": file_hash}, limit=1)["ids"])
        except Exception as exc:
            raise VectorStoreError(f"Vector database read failed: {exc}") from exc

    def add_chunks(self, chunks: List[Document], batch_size: int = 64) -> None:
        """Embed and store chunks. If anything fails midway, partial inserts are rolled back."""
        if not chunks:
            raise VectorStoreError("There are no chunks to store.")
        all_ids = [c.metadata["chunk_id"] for c in chunks]
        try:
            for start in range(0, len(chunks), batch_size):
                self._store.add_documents(chunks[start:start + batch_size],
                                          ids=all_ids[start:start + batch_size])
        except Exception as exc:
            try:
                self._store.delete(ids=all_ids)  # roll back so we never keep half a document
            except Exception:
                pass
            if isinstance(exc, RAGError):
                raise
            raise VectorStoreError(f"Failed to store document chunks: {exc}") from exc

    def similarity_search(self, query: str, k: int) -> List[Tuple[Document, float]]:
        """Return (chunk, distance) pairs; a smaller distance means a closer match."""
        try:
            return self._store.similarity_search_with_score(query, k=k)
        except RAGError:
            raise
        except Exception as exc:
            raise VectorStoreError(f"Vector database search failed: {exc}") from exc

    def is_empty(self) -> bool:
        try:
            return not self._store.get(limit=1)["ids"]
        except Exception as exc:
            raise VectorStoreError(f"Vector database read failed: {exc}") from exc

    def list_documents(self) -> List[Dict]:
        """Summarise stored documents: name, type and number of chunks."""
        try:
            metadatas = self._store.get(include=["metadatas"])["metadatas"] or []
        except Exception as exc:
            raise VectorStoreError(f"Vector database read failed: {exc}") from exc
        summary: Dict[str, Dict] = {}
        for meta in metadatas:
            key = meta.get("file_hash", meta.get("source", "?"))
            entry = summary.setdefault(key, {"name": meta.get("source", "?"),
                                             "file_type": meta.get("file_type", "?"),
                                             "chunks": 0})
            entry["chunks"] += 1
        return sorted(summary.values(), key=lambda d: d["name"].lower())

    def reset(self) -> None:
        """Delete the whole collection and start with a fresh, empty one."""
        try:
            self._store.delete_collection()
        except Exception as exc:
            raise VectorStoreError(f"Could not reset the vector database: {exc}") from exc
        self._store = self._create_store()
