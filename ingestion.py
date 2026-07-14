"""
Document ingestion utilities.

Turns user-provided content (pasted text or uploaded PDF / DOCX / TXT / MD)
into chunked llama-index nodes, and tracks ingested sources in a small
persistent manifest used for de-duplication, listing, and deletion.

Flow:  parse -> chunk -> hash -> (dedup) -> nodes  ->  index.insert_nodes(...)
"""

import io
import os
import json
import uuid
import hashlib
import threading
from datetime import datetime, timezone
from typing import List, Optional, Dict, Any

import config

# Where the source manifest lives (vectors themselves live in Qdrant).
STORAGE_DIR = os.getenv("STORAGE_DIR", "./storage")
MANIFEST_PATH = os.path.join(STORAGE_DIR, "sources.json")

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".markdown"}


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------
def _ext(filename: str) -> str:
    return os.path.splitext(filename or "")[1].lower()


def parse_file(filename: str, data: bytes) -> str:
    """Extract plain text from an uploaded file based on its extension."""
    ext = _ext(filename)

    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        return "\n\n".join((page.extract_text() or "") for page in reader.pages).strip()

    if ext == ".docx":
        import docx

        document = docx.Document(io.BytesIO(data))
        return "\n".join(p.text for p in document.paragraphs).strip()

    if ext in (".txt", ".md", ".markdown"):
        return data.decode("utf-8", errors="ignore").strip()

    raise ValueError(
        f"Unsupported file type '{ext or filename}'. "
        f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
    )


def source_type(filename: str) -> str:
    ext = _ext(filename)
    return {
        ".pdf": "pdf",
        ".docx": "docx",
        ".txt": "txt",
        ".md": "md",
        ".markdown": "md",
    }.get(ext, "text")


# --------------------------------------------------------------------------
# Hashing + chunking
# --------------------------------------------------------------------------
def content_hash(text: str) -> str:
    """Stable hash of normalized content, used for de-duplication."""
    normalized = " ".join(text.split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def build_nodes(source_id: str, source_name: str, text: str):
    """
    Split text into chunked nodes using RecursiveCharacterTextSplitter, which
    splits at natural boundaries (paragraph -> sentence -> word) to preserve
    semantic coherence. Each node is tagged with the owning source id so the
    whole source can be deleted later via ref_doc_id.
    """
    from llama_index.core import Document
    from llama_index.core.node_parser import LangchainNodeParser
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    document = Document(
        text=text,
        doc_id=source_id,  # becomes node.ref_doc_id -> enables per-source delete
        metadata={"source_id": source_id, "source_name": source_name},
    )
    parser = LangchainNodeParser(
        RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
        )
    )
    return parser.get_nodes_from_documents([document])


# --------------------------------------------------------------------------
# Source manifest (persistent, survives restart)
# --------------------------------------------------------------------------
class SourceManifest:
    """Thread-safe JSON-backed registry of ingested sources."""

    def __init__(self, path: str = MANIFEST_PATH):
        self.path = path
        self._lock = threading.Lock()
        self._sources: Dict[str, Dict[str, Any]] = {}
        self._load()

    def _load(self):
        if os.path.exists(self.path):
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self._sources = {s["id"]: s for s in data.get("sources", [])}
            except (json.JSONDecodeError, OSError, KeyError):
                self._sources = {}

    def _save(self):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"sources": list(self._sources.values())}, f, indent=2)
        os.replace(tmp, self.path)

    def has_hash(self, h: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            for s in self._sources.values():
                if s.get("hash") == h:
                    return s
            return None

    def add(self, record: Dict[str, Any]):
        with self._lock:
            self._sources[record["id"]] = record
            self._save()

    def remove(self, source_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            record = self._sources.pop(source_id, None)
            if record is not None:
                self._save()
            return record

    def get(self, source_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._sources.get(source_id)

    def list(self) -> List[Dict[str, Any]]:
        with self._lock:
            return sorted(
                self._sources.values(),
                key=lambda s: s.get("created_at", ""),
                reverse=True,
            )

    def count(self) -> int:
        with self._lock:
            return len(self._sources)


def new_source_id() -> str:
    return uuid.uuid4().hex


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
