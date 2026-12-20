"""Glue module: connects loader -> splitter -> embeddings -> vector store -> retriever -> LLM.

app.py (and the tests) only talk to RAGPipeline, which keeps the UI code simple.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from src.config import ALLOWED_EXTENSIONS, Settings, get_settings
from src.document_loader import (compute_file_hash, load_document, safe_filename,
                                 save_upload, validate_extension)
from src.embedding_manager import get_embeddings
from src.exceptions import EmptyDocumentError
from src.qa_chain import QAChain, QAResult, get_llm
from src.retriever import DocumentRetriever
from src.text_splitter import split_documents
from src.vector_store import VectorStoreManager


@dataclass(frozen=True)
class IngestResult:
    filename: str
    status: str  # "indexed" or "skipped" (already in the knowledge base)
    pages: int = 0
    chunks: int = 0


class RAGPipeline:
    def __init__(self, store: VectorStoreManager, llm, settings: Settings):
        self.settings = settings
        self.store = store
        self.retriever = DocumentRetriever(store, settings.top_k, settings.max_distance)
        self.qa_chain = QAChain(llm)

    @classmethod
    def from_settings(cls, settings: Optional[Settings] = None) -> "RAGPipeline":
        settings = settings or get_settings()
        embeddings = get_embeddings(settings)
        store = VectorStoreManager(embeddings, settings.vectorstore_dir, settings.collection_name)
        return cls(store, get_llm(settings), settings)

    def ingest_file(self, filename: str, data: bytes, chunk_size: Optional[int] = None,
                    chunk_overlap: Optional[int] = None) -> IngestResult:
        """Validate, load, chunk, embed and store one uploaded file."""
        validate_extension(filename)
        if not data:
            raise EmptyDocumentError(f"'{filename}' is empty.")
        name = safe_filename(filename)
        file_hash = compute_file_hash(data)
        if self.store.has_document(file_hash):
            return IngestResult(name, "skipped")  # same content already embedded

        path = save_upload(name, data, self.settings.data_dir)
        try:
            pages = load_document(path, display_name=name, file_hash=file_hash)
            chunks = split_documents(pages, chunk_size or self.settings.chunk_size,
                                     self.settings.chunk_overlap if chunk_overlap is None else chunk_overlap)
            self.store.add_chunks(chunks)
        except Exception:
            path.unlink(missing_ok=True)  # don't keep files that failed to index
            raise
        return IngestResult(name, "indexed", pages=len(pages), chunks=len(chunks))

    def ask(self, question: str, top_k: Optional[int] = None) -> QAResult:
        chunks = self.retriever.retrieve(question, top_k)
        return self.qa_chain.answer(question, chunks)

    def list_documents(self) -> List[Dict]:
        return self.store.list_documents()

    def reset(self) -> None:
        """Empty the vector database and delete saved uploads."""
        self.store.reset()
        data_dir = Path(self.settings.data_dir)
        if data_dir.exists():
            for item in data_dir.iterdir():
                if item.is_file() and item.suffix.lower() in ALLOWED_EXTENSIONS:
                    item.unlink(missing_ok=True)
