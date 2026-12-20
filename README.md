# 📄 Document-Based Question Answering System using RAG, LangChain, ChromaDB and Gemini

Upload PDF/TXT files, ask questions in plain English, and get answers that come **only** from your documents - with the source filename and page number for every answer.

## Project overview
A Retrieval-Augmented Generation (RAG) application. Documents are split into chunks, converted to embeddings, stored in ChromaDB, and the most relevant chunks are given to Google Gemini, which is instructed to answer strictly from them.

## Problem statement
Large language models answer fluently but can invent facts ("hallucinate") and know nothing about your private documents. Searching long PDFs by hand is slow. This project provides trustworthy, citeable answers grounded in user-provided files.

## Objectives
- Answer questions strictly from uploaded documents.
- Show source file + original PDF page for every answer.
- Refuse to guess: reply *"I could not find this information in the uploaded documents."* when the answer is absent.
- Persist embeddings so documents are not re-embedded.

## Features
- Multi-file PDF/TXT upload with format validation and empty/corrupted file handling
- Page-aware PDF loading (human-readable 1-based page numbers)
- Configurable chunk size, overlap and top-k
- Persistent ChromaDB store, duplicate-file detection, one-click reset
- Strict-grounding prompt, deterministic citations built from metadata
- Friendly handling of missing/invalid API key, API outages, rate limits, DB errors
- Streamlit UI: chat history, clear chat, reset knowledge base

## Technology stack
Python 3 · LangChain (core, community, text-splitters) · langchain-chroma + ChromaDB · PyPDF · Google Gemini (`langchain-google-genai`) for LLM and embeddings · python-dotenv · Streamlit · pytest

## RAG architecture
```
Upload -> Loader (per-page Documents + metadata) -> Splitter (chunks keep metadata)
      -> Embeddings (Gemini) -> ChromaDB (persisted in ./vectorstore)

Question -> Embedding -> ChromaDB similarity search (top-k chunks + metadata)
         -> Prompt (numbered context) -> Gemini -> answer with [Source N] tags
         -> App maps N back to real filename/page from metadata -> Citations shown
```

**Key concepts**
- **Chunking** - long pages are cut into overlapping pieces so retrieval is precise and sentences aren't cut off at boundaries.
- **Embeddings** - lists of numbers capturing meaning; similar meaning = nearby vectors.
- **Vector database** - ChromaDB stores vectors + text + metadata and finds the nearest vectors quickly.
- **Retrieval** - the question is embedded with the same model and the top-k closest chunks are fetched.
- **Citations** - every chunk carries `source` and `page_number` metadata from loading time. The model only writes `[Source N]`; the app looks up N in the retrieved chunks. A made-up number is ignored, so a page can never be fabricated. PyPDF pages are 0-based, so `page_number = page + 1` is applied once, in `document_loader.py`.

## Project structure
```
RAG_Document_QA/
├── app.py                  # Streamlit UI
├── src/
│   ├── config.py           # settings, paths, .env loading, NOT_FOUND_MESSAGE
│   ├── exceptions.py       # custom errors + API-error translation + key redaction
│   ├── document_loader.py  # PDF/TXT -> Documents with source/page metadata
│   ├── text_splitter.py    # RecursiveCharacterTextSplitter + chunk ids
│   ├── embedding_manager.py# Gemini embeddings with batching/retries/clean errors
│   ├── vector_store.py     # ChromaDB: add, search, list, reset, persistence
│   ├── retriever.py        # top-k retrieval -> RetrievedChunk
│   ├── qa_chain.py         # strict prompt, Gemini call, citation mapping
│   └── pipeline.py         # connects every step; used by app.py and tests
├── tests/                  # offline pytest suite (fake embeddings + fake LLM)
├── data/  vectorstore/     # uploaded files / ChromaDB (git-ignored)
├── requirements.txt  .env.example  .gitignore  README.md
```
**Execution flow:** `app.py` -> `RAGPipeline.ingest_file` (loader -> splitter -> embeddings -> vector store) -> `RAGPipeline.ask` (retriever -> qa_chain -> result with citations) -> `app.py` displays answer and sources.

## Installation (Windows + VS Code)
Open the project folder in VS Code, then a terminal (Ctrl + `):
```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```
If activation is blocked: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then activate again.

## Environment setup
1. Create a free key at https://aistudio.google.com/apikey
2. `copy .env.example .env`
3. Edit `.env` and set `GOOGLE_API_KEY=your_real_key`

`.env` is git-ignored. Model names are configurable via `GEMINI_LLM_MODEL` / `GEMINI_EMBEDDING_MODEL`; if Google retires one, check https://ai.google.dev/gemini-api/docs/models and update `.env`.

## Run
```powershell
streamlit run app.py
```
Upload files -> **Process Documents** -> type a question -> **Ask Question**.

## Run the tests
```powershell
pytest -v
```
The suite is offline: it uses fake embeddings and a fake LLM, so it needs no API key and checks loading, page numbers, chunking, persistence, retrieval, citations, absent answers, invalid files and API-error handling. Real Gemini calls are not covered by it - verify those manually with your key.

## Example
**Q:** How long is the warranty period?
**A:** The warranty lasts 24 months from the date of purchase [Source 1].
**Sources:** `[Source 1] manual.pdf, page 2` + the excerpt used.

**Q:** Who won the 1998 football World Cup? (not in the document)
**A:** I could not find this information in the uploaded documents.

## Screenshots
| Upload & process | Answer with citations |
|---|---|
| _(add screenshot)_ | _(add screenshot)_ |

## Limitations
- Scanned/image-only PDFs have no extractable text (no OCR).
- Page numbers are physical PDF pages, not printed labels (e.g. roman numerals).
- Re-uploading a changed file with new chunk settings requires **Reset knowledge base** to re-index; identical files are skipped.
- Answer quality depends on retrieval; very broad questions may need a higher top-k.
- Free-tier Gemini quotas can cause rate-limit errors on large documents.

## Future improvements
OCR support, re-ranking, hybrid (keyword + vector) search, per-document deletion, conversation memory, streaming answers, Docker deployment.

## Upload to GitHub
```powershell
git init
git add .
git status          # confirm .env is NOT listed
git commit -m "Initial commit: RAG document QA"
git branch -M main
git remote add origin https://github.com/<your-username>/RAG_Document_QA.git
git push -u origin main
```
Create the empty repository on github.com first. If you ever commit a key by mistake, revoke it in Google AI Studio immediately.

## Author
Nandini Gopal Landge
- B.Tech CSE (AI & ML) -
- nandinilandge79@gmail.com
