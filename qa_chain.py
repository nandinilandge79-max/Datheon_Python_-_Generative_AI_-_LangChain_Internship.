"""Step 6: ask Gemini to answer strictly from the retrieved chunks.

Citations are NOT trusted to the model. The model only writes tags like [Source 2];
we map each tag back to the real filename/page stored in the chunk metadata. A tag that
doesn't match a retrieved chunk is ignored, so page numbers can't be fabricated.
"""
import re
from dataclasses import dataclass, field
from typing import List, Optional

from langchain_core.prompts import ChatPromptTemplate

from src.config import NOT_FOUND_MESSAGE, Settings, get_settings, require_api_key
from src.exceptions import InvalidConfigError, LLMResponseError, NoRelevantDocumentsError, RAGError, translate_api_error
from src.retriever import RetrievedChunk

SYSTEM_PROMPT = """You are a careful assistant that answers questions strictly from document excerpts given in the CONTEXT.

Rules:
1. Answer ONLY with information found in the CONTEXT.
2. Never invent facts, numbers, names or citations.
3. If the answer is not available in the CONTEXT, reply with exactly this sentence and nothing else: "{not_found}"
4. Do not use outside or general knowledge to fill missing information.
5. If the CONTEXT answers only part of the question, clearly separate what the documents directly state from what cannot be established from them.
6. After each statement, cite the supporting excerpt as [Source N], using ONLY the N numbers shown in the CONTEXT. Do not write file names or page numbers yourself; they are attached automatically from document metadata.
7. Write clear, concise, easy-to-understand answers."""

PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "CONTEXT:\n{context}\n\nQUESTION: {question}"),
])


@dataclass(frozen=True)
class SourceCitation:
    number: int
    filename: str
    page_number: Optional[int]
    excerpt: str

    @property
    def label(self) -> str:
        page = f"page {self.page_number}" if self.page_number is not None else "text file"
        return f"[Source {self.number}] {self.filename}, {page}"


@dataclass
class QAResult:
    answer: str
    found: bool
    sources: List[SourceCitation] = field(default_factory=list)
    retrieved: List[RetrievedChunk] = field(default_factory=list)


def format_context(chunks: List[RetrievedChunk]) -> str:
    """Number each chunk and label it with its real file/page so the model can cite it."""
    blocks = [
        f"[Source {i}] (file: {c.source}, page: {c.page_label})\n{c.text}"
        for i, c in enumerate(chunks, start=1)
    ]
    return "\n\n---\n\n".join(blocks)


def _response_text(response) -> str:
    """Extract plain text from a model reply (content can be a string or a list of blocks)."""
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type", "text") == "text":
                parts.append(block.get("text", ""))
        return "".join(parts)
    return str(content)


def _is_not_found(answer: str) -> bool:
    """True when the answer is just the 'not found' sentence (not a partial answer)."""
    normalized = answer.strip().strip('"').rstrip(".").lower()
    target = NOT_FOUND_MESSAGE.rstrip(".").lower()
    return normalized == target or (target in normalized and len(normalized) < len(target) + 15)


class QAChain:
    def __init__(self, llm):
        self._llm = llm

    def answer(self, question: str, chunks: List[RetrievedChunk]) -> QAResult:
        if not chunks:
            raise NoRelevantDocumentsError("No retrieved context was available to answer the question.")

        messages = PROMPT.format_messages(
            not_found=NOT_FOUND_MESSAGE, context=format_context(chunks), question=question.strip()
        )
        try:
            response = self._llm.invoke(messages)
        except Exception as exc:
            raise translate_api_error(exc, LLMResponseError, "Answer generation failed") from exc

        text = _response_text(response).strip()
        if not text:
            raise LLMResponseError("The model returned an empty response. Please try again.")

        if _is_not_found(text):
            return QAResult(answer=NOT_FOUND_MESSAGE, found=False, sources=[], retrieved=chunks)

        # Map [Source N] tags back to real metadata; ignore numbers that don't exist.
        cited = sorted({int(n) for n in re.findall(r"Source\s+(\d+)", text, re.IGNORECASE)
                        if 1 <= int(n) <= len(chunks)})
        numbers = cited or list(range(1, len(chunks) + 1))  # fallback: show everything retrieved
        sources = [
            SourceCitation(number=n, filename=chunks[n - 1].source,
                           page_number=chunks[n - 1].page_number,
                           excerpt=chunks[n - 1].text.strip())
            for n in numbers
        ]
        return QAResult(answer=text, found=True, sources=sources, retrieved=chunks)


def get_llm(settings: Optional[Settings] = None):
    """Build the Gemini chat model (temperature 0 = deterministic, least likely to improvise)."""
    settings = settings or get_settings()
    api_key = require_api_key(settings)
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
    except ImportError as exc:
        raise InvalidConfigError(
            "langchain-google-genai is not installed. Run: pip install -r requirements.txt"
        ) from exc
    return ChatGoogleGenerativeAI(model=settings.llm_model, google_api_key=api_key, temperature=0)
