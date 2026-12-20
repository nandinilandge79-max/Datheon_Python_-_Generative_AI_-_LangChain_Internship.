"""Step 2: cut long pages into small overlapping chunks.

Why? Embedding models and LLM prompts work best on focused passages. Smaller chunks
make retrieval more precise. Overlap keeps sentences that straddle a boundary intact.
"""
from collections import defaultdict
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.exceptions import InvalidConfigError


def split_documents(documents: List[Document], chunk_size: int = 1000,
                    chunk_overlap: int = 200) -> List[Document]:
    """Split documents into chunks. Metadata (source, page_number, ...) is copied to every chunk."""
    if chunk_size <= 0:
        raise InvalidConfigError("chunk_size must be greater than 0.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise InvalidConfigError("chunk_overlap must be 0 or more and smaller than chunk_size.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,  # records where each chunk starts inside its page
    )
    # split_documents() copies each page's metadata onto its chunks -> page citations survive.
    chunks = splitter.split_documents(documents)

    # Give every chunk a unique, stable id (needed by ChromaDB).
    counters = defaultdict(int)
    for chunk in chunks:
        meta = chunk.metadata
        key = (meta.get("file_hash", "nohash"), meta.get("page_number", 0))
        meta["chunk_id"] = f"{key[0]}-p{key[1]}-c{counters[key]}"
        counters[key] += 1
    return chunks
