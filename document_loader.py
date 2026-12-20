"""Step 1 of the pipeline: read PDF/TXT files into LangChain Document objects.

Every Document carries metadata that later becomes the citation:
    source       -> original filename (e.g. "report.pdf")
    page_number  -> HUMAN-readable page (1-based). PyPDFLoader reports 0-based pages,
                    so we add 1 here, exactly once.
    file_hash    -> fingerprint of the file, used to avoid re-embedding the same file.
"""
import hashlib
import re
from pathlib import Path
from typing import List, Optional

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document

from src.config import ALLOWED_EXTENSIONS
from src.exceptions import EmptyDocumentError, InvalidDocumentError, UnsupportedFileTypeError


def compute_file_hash(data: bytes) -> str:
    """Short SHA-256 fingerprint of the file contents."""
    return hashlib.sha256(data).hexdigest()[:16]


def validate_extension(filename: str) -> str:
    """Return the lowercase extension, or raise if the file type is unsupported."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise UnsupportedFileTypeError(
            f"Unsupported file type '{ext or 'none'}' for '{filename}'. Upload PDF or TXT files only."
        )
    return ext


def safe_filename(filename: str) -> str:
    """Strip folders and odd characters so uploads can't escape the data folder."""
    name = Path(filename).name
    return re.sub(r"[^A-Za-z0-9._\- ]", "_", name) or "upload"


def save_upload(filename: str, data: bytes, data_dir: Path) -> Path:
    """Write uploaded bytes to disk (LangChain loaders read from file paths)."""
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / safe_filename(filename)
    path.write_bytes(data)
    return path


def _load_pdf(path: Path, display_name: str, file_hash: str) -> List[Document]:
    try:
        pages = PyPDFLoader(str(path)).load()  # one Document per page
    except Exception as exc:  # pypdf raises several different error types
        raise InvalidDocumentError(
            f"'{display_name}' could not be read. It may be corrupted or password-protected."
        ) from exc

    documents: List[Document] = []
    for index, page in enumerate(pages):
        if not page.page_content.strip():
            continue  # skip blank / image-only pages
        zero_based = page.metadata.get("page", index)
        documents.append(Document(
            page_content=page.page_content,
            metadata={
                "source": display_name,
                "page_number": int(zero_based) + 1,  # 0-based -> human-readable
                "file_type": "pdf",
                "file_hash": file_hash,
            },
        ))
    if not documents:
        raise EmptyDocumentError(
            f"'{display_name}' contains no extractable text (it may be a scanned image PDF)."
        )
    return documents


def _load_txt(path: Path, display_name: str, file_hash: str) -> List[Document]:
    raw: Optional[List[Document]] = None
    for encoding in ("utf-8", "latin-1"):  # latin-1 accepts any byte, so it is the last resort
        try:
            raw = TextLoader(str(path), encoding=encoding).load()
            break
        except Exception:
            continue
    if raw is None:
        raise InvalidDocumentError(f"'{display_name}' could not be read as text.")

    text = "\n".join(doc.page_content for doc in raw).strip()
    if not text:
        raise EmptyDocumentError(f"'{display_name}' is empty.")
    # Text files have no pages, so we deliberately leave out "page_number".
    return [Document(
        page_content=text,
        metadata={"source": display_name, "file_type": "txt", "file_hash": file_hash},
    )]


def load_document(path: Path, display_name: Optional[str] = None,
                  file_hash: Optional[str] = None) -> List[Document]:
    """Load a PDF or TXT file and return Documents with citation metadata."""
    path = Path(path)
    display_name = display_name or path.name
    ext = validate_extension(display_name)
    if not path.exists():
        raise InvalidDocumentError(f"File not found: {display_name}")
    file_hash = file_hash or compute_file_hash(path.read_bytes())
    if ext == ".pdf":
        return _load_pdf(path, display_name, file_hash)
    return _load_txt(path, display_name, file_hash)
