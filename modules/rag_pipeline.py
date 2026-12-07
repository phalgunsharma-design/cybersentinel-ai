"""RAG pipeline using PyPDF, LangChain text splitters, Sentence-Transformers, and ChromaDB."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

from config.settings import (
    CHROMA_COLLECTION_NAME,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_MODEL_NAME,
    KNOWLEDGE_BASE_DIR,
    RETRIEVAL_TOP_K,
    VECTORSTORE_DIR,
)
from utils.helpers import sanitize_filename

_EMBEDDING_MODEL_CACHE: dict[str, SentenceTransformer] = {}


def get_embedding_model(model_name: str = EMBEDDING_MODEL_NAME) -> SentenceTransformer:
    """Load and cache the Hugging Face sentence-transformer model (preferring local cache)."""
    if model_name not in _EMBEDDING_MODEL_CACHE:
        try:
            _EMBEDDING_MODEL_CACHE[model_name] = SentenceTransformer(
                model_name, local_files_only=True
            )
        except Exception:  # noqa: BLE001
            _EMBEDDING_MODEL_CACHE[model_name] = SentenceTransformer(model_name)
    return _EMBEDDING_MODEL_CACHE[model_name]


@dataclass
class RetrievedPassage:
    """Single retrieved passage from the threat intelligence vector database."""

    content: str
    source: str
    page: int
    distance: float
    similarity_score: float


@dataclass
class IngestionSummary:
    """Summary of document ingestion into ChromaDB."""

    filename: str
    pages_extracted: int
    chunks_created: int
    status: str
    message: str


class ThreatIntelRAG:
    """Manages PDF/text ingestion, chunking, Hugging Face embeddings, and ChromaDB retrieval."""

    def __init__(
        self,
        persist_dir: Path | str = VECTORSTORE_DIR,
        collection_name: str = CHROMA_COLLECTION_NAME,
        embedding_model_name: str = EMBEDDING_MODEL_NAME,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.embedding_model_name = embedding_model_name
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate normalized dense embeddings using SentenceTransformer."""
        model = get_embedding_model(self.embedding_model_name)
        embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return embeddings.tolist()

    def extract_pages_from_file(self, file_path: Path) -> list[tuple[int, str]]:
        """Extract text per page from PDF, TXT, or MD files."""
        suffix = file_path.suffix.lower()
        pages: list[tuple[int, str]] = []

        if suffix == ".pdf":
            reader = PdfReader(str(file_path))
            for idx, page in enumerate(reader.pages, start=1):
                text = (page.extract_text() or "").strip()
                if text:
                    pages.append((idx, text))
        elif suffix in {".txt", ".md"}:
            text = file_path.read_text(encoding="utf-8", errors="ignore").strip()
            if text:
                pages.append((1, text))
        else:
            raise ValueError(f"Unsupported file format: {suffix}")

        return pages

    def ingest_file(self, file_path: Path | str) -> IngestionSummary:
        """Extract, chunk, embed, and store a document in ChromaDB."""
        path = Path(file_path)
        if not path.exists():
            return IngestionSummary(
                filename=path.name,
                pages_extracted=0,
                chunks_created=0,
                status="error",
                message=f"File not found: {path}",
            )

        try:
            pages = self.extract_pages_from_file(path)
        except Exception as exc:  # noqa: BLE001
            return IngestionSummary(
                filename=path.name,
                pages_extracted=0,
                chunks_created=0,
                status="error",
                message=f"Failed to extract text: {exc}",
            )

        if not pages:
            return IngestionSummary(
                filename=path.name,
                pages_extracted=0,
                chunks_created=0,
                status="warning",
                message="No readable text could be extracted from this document.",
            )

        # Remove previous chunks for this filename to prevent duplicates on re-ingestion
        self._delete_by_source(path.name)

        documents: list[str] = []
        metadatas: list[dict[str, Any]] = []
        ids: list[str] = []

        for page_num, page_text in pages:
            chunks = self.text_splitter.split_text(page_text)
            for chunk_idx, chunk in enumerate(chunks):
                clean_chunk = chunk.strip()
                if not clean_chunk:
                    continue
                digest = hashlib.sha1(
                    f"{path.name}:p{page_num}:c{chunk_idx}:{clean_chunk[:80]}".encode("utf-8")
                ).hexdigest()[:16]
                documents.append(clean_chunk)
                metadatas.append(
                    {
                        "source": path.name,
                        "page": int(page_num),
                        "chunk_index": int(chunk_idx),
                    }
                )
                ids.append(f"{sanitize_filename(path.name)}_{page_num}_{chunk_idx}_{digest}")

        if not documents:
            return IngestionSummary(
                filename=path.name,
                pages_extracted=len(pages),
                chunks_created=0,
                status="warning",
                message="Document text produced zero non-empty chunks.",
            )

        embeddings = self._embed_texts(documents)
        self.collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings,
        )

        return IngestionSummary(
            filename=path.name,
            pages_extracted=len(pages),
            chunks_created=len(documents),
            status="success",
            message=f"Indexed {len(documents)} chunks across {len(pages)} page(s).",
        )

    def ingest_uploaded_bytes(self, filename: str, raw_bytes: bytes) -> IngestionSummary:
        """Persist an uploaded document into knowledge_base/ and ingest it into ChromaDB."""
        safe_name = sanitize_filename(filename)
        target_path = KNOWLEDGE_BASE_DIR / safe_name
        target_path.write_bytes(raw_bytes)
        return self.ingest_file(target_path)

    def ingest_directory(self, directory: Path | str = KNOWLEDGE_BASE_DIR) -> list[IngestionSummary]:
        """Ingest all supported documents in a directory."""
        dir_path = Path(directory)
        if not dir_path.exists():
            return []
        summaries: list[IngestionSummary] = []
        for item in sorted(dir_path.iterdir()):
            if item.is_file() and item.suffix.lower() in {".pdf", ".txt", ".md"}:
                summaries.append(self.ingest_file(item))
        return summaries

    def retrieve(self, query: str, top_k: int = RETRIEVAL_TOP_K) -> list[RetrievedPassage]:
        """Perform semantic similarity search against indexed cybersecurity documents."""
        if not query or not query.strip():
            return []

        count = self.collection.count()
        if count == 0:
            return []

        query_embedding = self._embed_texts([query.strip()])[0]
        k = min(int(top_k), count)
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )

        passages: list[RetrievedPassage] = []
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]

        for doc, meta, dist in zip(docs, metas, dists):
            dist_val = float(dist)
            sim_score = max(0.0, min(1.0, 1.0 - dist_val))
            passages.append(
                RetrievedPassage(
                    content=doc,
                    source=str(meta.get("source", "Unknown")),
                    page=int(meta.get("page", 1)),
                    distance=round(dist_val, 4),
                    similarity_score=round(sim_score, 4),
                )
            )
        return passages

    def list_indexed_documents(self) -> list[dict[str, Any]]:
        """Summarize indexed documents, chunk counts, and page coverage."""
        count = self.collection.count()
        if count == 0:
            return []

        data = self.collection.get(include=["metadatas"])
        metadatas = data.get("metadatas", []) or []
        grouped: dict[str, dict[str, Any]] = {}

        for meta in metadatas:
            src = str(meta.get("source", "Unknown"))
            page = int(meta.get("page", 1))
            if src not in grouped:
                grouped[src] = {"document": src, "chunks": 0, "pages": set()}
            grouped[src]["chunks"] += 1
            grouped[src]["pages"].add(page)

        summary = []
        for item in grouped.values():
            pages_sorted = sorted(item["pages"])
            summary.append(
                {
                    "document": item["document"],
                    "chunks": item["chunks"],
                    "pages_covered": f"{pages_sorted[0]}-{pages_sorted[-1]}" if len(pages_sorted) > 1 else str(pages_sorted[0]),
                    "page_count": len(pages_sorted),
                }
            )
        return sorted(summary, key=lambda x: x["document"])

    def get_collection_stats(self) -> dict[str, int]:
        """Return total indexed chunks and document count."""
        docs = self.list_indexed_documents()
        return {
            "total_chunks": int(self.collection.count()),
            "total_documents": int(len(docs)),
        }

    def clear_knowledge_base(self) -> None:
        """Delete and recreate the ChromaDB collection."""
        self.client.delete_collection(name=self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def _delete_by_source(self, source_name: str) -> None:
        """Delete existing chunks belonging to a given source filename."""
        try:
            existing = self.collection.get(where={"source": source_name})
            ids = existing.get("ids", [])
            if ids:
                self.collection.delete(ids=ids)
        except Exception:  # noqa: BLE001
            pass
