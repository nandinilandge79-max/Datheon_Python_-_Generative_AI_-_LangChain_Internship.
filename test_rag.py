"""Offline tests (fake embeddings + fake LLM). Run with:  pytest -v"""
import pytest

from src.config import NOT_FOUND_MESSAGE, get_settings, require_api_key
from src.document_loader import load_document
from src.embedding_manager import SafeEmbeddings
from src.exceptions import (APIUnavailableError, EmbeddingError, EmptyDocumentError,
                            EmptyKnowledgeBaseError, InvalidAPIKeyError, InvalidConfigError,
                            InvalidDocumentError, LLMResponseError, MissingAPIKeyError,
                            RateLimitError, UnsupportedFileTypeError)
from src.text_splitter import split_documents
from src.vector_store import VectorStoreManager
from tests.conftest import PAGES, FakeEmbeddings, FakeLLM, build_pdf


# 1 + 2: load a PDF and extract text with correct (1-based) page numbers
def test_load_pdf_and_extract_text(pdf_path):
    docs = load_document(pdf_path, "manual.pdf")
    assert len(docs) == 3
    assert "warranty period" in docs[1].page_content
    assert [d.metadata["page_number"] for d in docs] == [1, 2, 3]
    assert all(d.metadata["source"] == "manual.pdf" for d in docs)


def test_load_text_file(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("Hello world notes.", encoding="utf-8")
    docs = load_document(path, "notes.txt")
    assert docs[0].metadata["source"] == "notes.txt" and "page_number" not in docs[0].metadata


# 3: splitting keeps page metadata
def test_split_preserves_metadata(pdf_path):
    docs = load_document(pdf_path, "manual.pdf")
    chunks = split_documents(docs, chunk_size=30, chunk_overlap=5)
    assert len(chunks) > len(docs)
    assert all(c.metadata["source"] == "manual.pdf" and c.metadata["page_number"] in (1, 2, 3) for c in chunks)
    assert len({c.metadata["chunk_id"] for c in chunks}) == len(chunks)


def test_split_rejects_bad_config(pdf_path):
    docs = load_document(pdf_path, "manual.pdf")
    with pytest.raises(InvalidConfigError):
        split_documents(docs, chunk_size=100, chunk_overlap=100)


# 4: embeddings (+ error translation, retries)
def test_embeddings_generate_and_wrap_errors():
    emb = SafeEmbeddings(FakeEmbeddings(), batch_size=2)
    vectors = emb.embed_documents(["a b", "c d", "e f"])
    assert len(vectors) == 3 and len(vectors[0]) == FakeEmbeddings.DIM

    class Broken(FakeEmbeddings):
        def embed_documents(self, texts):
            raise RuntimeError("something odd")
    with pytest.raises(EmbeddingError):
        SafeEmbeddings(Broken(), retry_delay=0).embed_documents(["x"])

    class Quota(FakeEmbeddings):
        def embed_query(self, text):
            raise RuntimeError("429 quota exceeded")
    with pytest.raises(RateLimitError):
        SafeEmbeddings(Quota(), retry_delay=0).embed_query("x")


# 5: save, retrieve, persist, no re-embedding, reset
def test_vector_store_persistence_duplicates_and_reset(make_pipeline, settings, pdf_path):
    pipe = make_pipeline(FakeLLM("x"))
    data = pdf_path.read_bytes()
    assert pipe.ingest_file("manual.pdf", data).status == "indexed"
    assert pipe.ingest_file("manual.pdf", data).status == "skipped"  # same file -> not re-embedded

    reopened = VectorStoreManager(FakeEmbeddings(), settings.vectorstore_dir, settings.collection_name)
    assert not reopened.is_empty()  # data survived "restart"
    assert reopened.list_documents()[0]["name"] == "manual.pdf"

    pipe.reset()
    assert pipe.store.is_empty() and pipe.list_documents() == []


# 6 + 7: answering from a PDF with the correct source page
def test_answer_cites_correct_page(make_pipeline, pdf_path):
    llm = FakeLLM("The warranty lasts 24 months [Source 1].")
    pipe = make_pipeline(llm)
    pipe.ingest_file("manual.pdf", pdf_path.read_bytes(), chunk_size=1000, chunk_overlap=0)
    result = pipe.ask("How long is the warranty period?", top_k=1)
    assert result.found
    assert result.sources[0].filename == "manual.pdf" and result.sources[0].page_number == 2
    assert "24 months" in result.sources[0].excerpt
    prompt_text = " ".join(m.content for m in llm.last_messages)
    assert "Answer ONLY" in prompt_text and "page: 2" in prompt_text


def test_invented_source_numbers_are_ignored(make_pipeline, pdf_path):
    pipe = make_pipeline(FakeLLM("Something [Source 99]."))
    pipe.ingest_file("manual.pdf", pdf_path.read_bytes())
    result = pipe.ask("warranty", top_k=2)
    assert {s.number for s in result.sources} <= {1, 2}  # only real retrieved chunks
    assert all(s.page_number in (1, 2, 3) for s in result.sources)


# 8: answer absent from the PDF
def test_not_found_has_no_sources(make_pipeline, pdf_path):
    pipe = make_pipeline(FakeLLM(NOT_FOUND_MESSAGE))
    pipe.ingest_file("manual.pdf", pdf_path.read_bytes())
    result = pipe.ask("Who won the 1998 football world cup?")
    assert not result.found and result.answer == NOT_FOUND_MESSAGE and result.sources == []


def test_empty_knowledge_base(make_pipeline):
    with pytest.raises(EmptyKnowledgeBaseError):
        make_pipeline(FakeLLM("x")).ask("anything?")


# 9: invalid files
def test_invalid_files(make_pipeline, tmp_path):
    pipe = make_pipeline(FakeLLM("x"))
    with pytest.raises(UnsupportedFileTypeError):
        pipe.ingest_file("image.png", b"data")
    with pytest.raises(EmptyDocumentError):
        pipe.ingest_file("empty.txt", b"")
    with pytest.raises(EmptyDocumentError):
        pipe.ingest_file("blank.txt", b"   \n  ")
    with pytest.raises(InvalidDocumentError):
        pipe.ingest_file("broken.pdf", b"this is not a pdf at all")
    with pytest.raises(EmptyDocumentError):
        pipe.ingest_file("blankpage.pdf", build_pdf([""]))
    assert pipe.store.is_empty()  # nothing half-stored


# 10: API errors
@pytest.mark.parametrize("message, expected", [
    ("400 API key not valid. Please pass a valid API key.", InvalidAPIKeyError),
    ("503 The model is overloaded", APIUnavailableError),
    ("429 RESOURCE_EXHAUSTED quota", RateLimitError),
    ("weird failure", LLMResponseError),
])
def test_llm_api_errors(make_pipeline, pdf_path, message, expected):
    pipe = make_pipeline(FakeLLM(error=RuntimeError(message)))
    pipe.ingest_file("manual.pdf", pdf_path.read_bytes())
    with pytest.raises(expected):
        pipe.ask("warranty period")


def test_empty_llm_reply_is_an_error(make_pipeline, pdf_path):
    pipe = make_pipeline(FakeLLM("   "))
    pipe.ingest_file("manual.pdf", pdf_path.read_bytes())
    with pytest.raises(LLMResponseError):
        pipe.ask("warranty period")


def test_missing_api_key(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(MissingAPIKeyError):
        require_api_key(get_settings())
    monkeypatch.setenv("GOOGLE_API_KEY", "your_api_key_here")
    with pytest.raises(MissingAPIKeyError):
        require_api_key(get_settings())
