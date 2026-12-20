"""Step 5: find the chunks most relevant to a question.

The question is embedded with the same model as the chunks, then ChromaDB returns the
top-k nearest chunks. Each result keeps its source filename and page number.
"""
from dataclasses import dataclass
from typing import List, Optional

from src.exceptions import EmptyKnowledgeBaseError, InvalidQuestionError, NoRelevantDocumentsError
from src.vector_store import VectorStoreManager


@dataclass(frozen=True)
class RetrievedChunk:
    text: str
    source: str
    page_number: Optional[int]  # None for TXT files
    distance: float
    chunk_id: str = ""

    @property
    def page_label(self) -> str:
        return str(self.page_number) if self.page_number is not None else "n/a (text file)"


class DocumentRetriever:
    def __init__(self, store: VectorStoreManager, top_k: int = 4,
                 max_distance: Optional[float] = None):
        self._store = store
        self._top_k = top_k
        self._max_distance = max_distance

    def retrieve(self, question: str, top_k: Optional[int] = None) -> List[RetrievedChunk]:
        question = (question or "").strip()
        if not question:
            raise InvalidQuestionError("Please type a question first.")
        if self._store.is_empty():
            raise EmptyKnowledgeBaseError("No documents have been processed yet. Upload and process a document first.")

        results = self._store.similarity_search(question, k=top_k or self._top_k)
        chunks = [
            RetrievedChunk(
                text=doc.page_content,
                source=doc.metadata.get("source", "unknown"),
                page_number=doc.metadata.get("page_number"),
                distance=float(distance),
                chunk_id=doc.metadata.get("chunk_id", ""),
            )
            for doc, distance in results
            if self._max_distance is None or distance <= self._max_distance
        ]
        if not chunks:
            raise NoRelevantDocumentsError("No relevant passages were found in the uploaded documents.")
        return chunks
