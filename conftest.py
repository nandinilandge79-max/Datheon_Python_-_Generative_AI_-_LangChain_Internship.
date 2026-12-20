"""Shared test helpers: a tiny PDF generator, fake embeddings and a fake LLM (no network needed)."""
import hashlib
import math
import re
from dataclasses import replace

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage

from src.config import get_settings
from src.pipeline import RAGPipeline
from src.vector_store import VectorStoreManager


def build_pdf(pages):
    """Create a minimal valid PDF with one line of text per page."""
    n = len(pages)
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(n))
    objs = ["<< /Type /Catalog /Pages 2 0 R >>",
            f"<< /Type /Pages /Kids [{kids}] /Count {n} >>",
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    for i, text in enumerate(pages):
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {5 + 2 * i} 0 R "
                    "/Resources << /Font << /F1 3 0 R >> >> >>")
        esc = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({esc}) Tj ET"
        objs.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, obj in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{obj}\nendobj\n".encode("latin-1")
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n".encode() + b"0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += (f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").encode()
    return bytes(out)


class FakeEmbeddings(Embeddings):
    """Bag-of-words hashing vectors: deterministic, offline, and keyword-aware."""
    DIM = 256

    def _vec(self, text):
        v = [0.0] * self.DIM
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.DIM] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class FakeLLM:
    """Stands in for Gemini. `reply` is a string; `error` is an exception to raise."""
    def __init__(self, reply="", error=None):
        self.reply, self.error, self.last_messages = reply, error, None

    def invoke(self, messages):
        self.last_messages = messages
        if self.error:
            raise self.error
        return AIMessage(content=self.reply)


PAGES = ["Introduction to the product alpha and its design.",
         "The warranty period is 24 months from the date of purchase.",
         "Contact customer support by email for any repair request."]


@pytest.fixture
def settings(tmp_path):
    return replace(get_settings(), google_api_key="test-key",
                   data_dir=tmp_path / "data", vectorstore_dir=tmp_path / "vs",
                   collection_name="test_collection")


@pytest.fixture
def make_pipeline(settings):
    def _make(llm):
        store = VectorStoreManager(FakeEmbeddings(), settings.vectorstore_dir, settings.collection_name)
        return RAGPipeline(store, llm, settings)
    return _make


@pytest.fixture
def pdf_path(tmp_path):
    path = tmp_path / "manual.pdf"
    path.write_bytes(build_pdf(PAGES))
    return path
