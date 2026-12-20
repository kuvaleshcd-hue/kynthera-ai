"""Retrieval-Augmented Generation (RAG) engine with ChromaDB and zero-dep local fallback."""

from __future__ import annotations

import hashlib
import logging
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_+#.-]+")
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
        "for", "from", "how", "i", "in", "is", "it", "me", "my", "of", "on",
        "or", "our", "tell", "that", "the", "this", "to", "was", "what", "when",
        "where", "which", "who", "why", "with", "work", "works", "you", "your",
    }
)
SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf"}


@dataclass
class KnowledgeChunk:
    chunk_id: str
    source: str
    category: str
    text: str
    file_path: str

    def to_dict(self) -> dict:
        return asdict(self)


def _tokenize(text: str) -> list[str]:
    tokens = [tok.lower() for tok in _TOKEN_RE.findall(text)]
    return [tok for tok in tokens if len(tok) > 1 and tok not in _STOPWORDS]


def _read_document(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".md", ".txt"}:
        return path.read_text(encoding="utf-8", errors="ignore")
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader  # type: ignore

            reader = PdfReader(str(path))
            pages = [page.extract_text() or "" for page in reader.pages]
            return "\n\n".join(pages)
        except ImportError:
            logger.warning(
                "Skipping PDF %s because pypdf is not installed. Run `pip install pypdf`.",
                path.name,
            )
            return ""
        except Exception as exc:
            logger.warning("Failed to parse PDF %s: %s", path.name, exc)
            return ""
    return ""


def chunk_text(text: str, max_chars: int = 750, overlap_chars: int = 120) -> list[str]:
    """Split markdown/plain text along paragraphs with gentle overlap."""
    cleaned = re.sub(r"\r\n?", "\n", text).strip()
    if not cleaned:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        if len(para) > max_chars:
            if current:
                chunks.append(current.strip())
                current = ""
            start = 0
            step = max(1, max_chars - overlap_chars)
            while start < len(para):
                piece = para[start : start + max_chars].strip()
                if piece:
                    chunks.append(piece)
                start += step
            continue

        if not current:
            current = para
        elif len(current) + len(para) + 2 <= max_chars:
            current = f"{current}\n\n{para}"
        else:
            chunks.append(current.strip())
            tail = current[-overlap_chars:].strip() if overlap_chars > 0 else ""
            current = f"{tail}\n\n{para}" if tail else para

    if current.strip():
        chunks.append(current.strip())
    return chunks


class LocalRAGIndex:
    """Pure-Python BM25 + cosine TF-IDF retriever (zero external downloads)."""

    def __init__(self) -> None:
        self.chunks: list[KnowledgeChunk] = []
        self._doc_tokens: list[list[str]] = []
        self._term_freqs: list[Counter[str]] = []
        self._doc_freqs: Counter[str] = Counter()
        self._avg_len: float = 1.0

    def rebuild(self, chunks: list[KnowledgeChunk]) -> None:
        self.chunks = list(chunks)
        self._doc_tokens = []
        self._term_freqs = []
        self._doc_freqs = Counter()

        total_len = 0
        for chunk in self.chunks:
            tokens = _tokenize(f"{chunk.source} {chunk.category} {chunk.text}")
            self._doc_tokens.append(tokens)
            tf = Counter(tokens)
            self._term_freqs.append(tf)
            for term in tf:
                self._doc_freqs[term] += 1
            total_len += len(tokens)

        self._avg_len = (total_len / len(self.chunks)) if self.chunks else 1.0

    def query(self, query_text: str, top_k: int = 4) -> list[dict]:
        if not self.chunks:
            return []
        q_tokens = _tokenize(query_text)
        if not q_tokens:
            return [
                {**chunk.to_dict(), "score": 0.0}
                for chunk in self.chunks[:top_k]
            ]

        n_docs = len(self.chunks)
        k1 = 1.5
        b = 0.75
        scored: list[tuple[float, KnowledgeChunk]] = []

        for idx, chunk in enumerate(self.chunks):
            tf = self._term_freqs[idx]
            doc_len = max(1, len(self._doc_tokens[idx]))
            score = 0.0
            for term in q_tokens:
                freq = tf.get(term, 0)
                if freq <= 0:
                    continue
                df = self._doc_freqs.get(term, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = freq + k1 * (1.0 - b + b * (doc_len / self._avg_len))
                score += idf * (freq * (k1 + 1.0)) / max(denom, 1e-9)

            if score > 0.0:
                scored.append((score, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            {**chunk.to_dict(), "score": round(score, 4)}
            for score, chunk in scored[:top_k]
        ]


class RAGEngine:
    """Indexes resume & project documents and retrieves grounded passages."""

    def __init__(
        self,
        knowledge_dir: Path,
        backend: str = "auto",
        chroma_dir: Path | None = None,
    ) -> None:
        self.knowledge_dir = knowledge_dir
        self.requested_backend = backend
        self.chroma_dir = chroma_dir or (knowledge_dir.parent.parent / "data" / "chroma")

        self._backend = "local"
        self._chroma_collection = None
        self._local_index = LocalRAGIndex()
        self._chunks: list[KnowledgeChunk] = []

        if backend in {"auto", "chroma"}:
            self._try_init_chroma(force=(backend == "chroma"))

        self.rebuild_index()

    @property
    def backend_name(self) -> str:
        return self._backend

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    def _try_init_chroma(self, force: bool = False) -> None:
        try:
            import chromadb  # type: ignore

            self.chroma_dir.mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(path=str(self.chroma_dir))
            self._chroma_collection = client.get_or_create_collection(
                name="avatar_copilot_knowledge"
            )
            self._backend = "chroma"
        except Exception as exc:
            if force:
                raise
            logger.info("ChromaDB unavailable (%s); using fast local BM25 RAG index.", exc)
            self._chroma_collection = None
            self._backend = "local"

    def list_documents(self) -> list[dict]:
        """Return metadata for every supported file inside the knowledge folder."""
        docs: list[dict] = []
        if not self.knowledge_dir.exists():
            return docs

        for path in sorted(self.knowledge_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            rel = path.relative_to(self.knowledge_dir)
            category = rel.parts[0] if len(rel.parts) > 1 else "general"
            stat = path.stat()
            docs.append(
                {
                    "name": path.name,
                    "category": category,
                    "relative_path": str(rel),
                    "size_bytes": stat.st_size,
                }
            )
        return docs

    def add_document(self, filename: str, content: bytes, category: str = "projects") -> Path:
        """Persist an uploaded resume or project document and re-index."""
        safe_category = "resume" if category.lower() == "resume" else "projects"
        safe_name = Path(filename).name.replace("..", "_")
        if Path(safe_name).suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type for {safe_name}. Use .md, .txt, or .pdf."
            )
        target_dir = self.knowledge_dir / safe_category
        target_dir.mkdir(parents=True, exist_ok=True)
        target_path = target_dir / safe_name
        target_path.write_bytes(content)
        self.rebuild_index()
        return target_path

    def delete_document(self, relative_path: str) -> bool:
        target = (self.knowledge_dir / relative_path).resolve()
        root = self.knowledge_dir.resolve()
        if root not in target.parents or not target.is_file():
            return False
        target.unlink()
        self.rebuild_index()
        return True

    def rebuild_index(self) -> int:
        """Re-scan all knowledge files and refresh the active index."""
        chunks: list[KnowledgeChunk] = []
        if self.knowledge_dir.exists():
            for path in sorted(self.knowledge_dir.rglob("*")):
                if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                    continue
                rel = path.relative_to(self.knowledge_dir)
                category = rel.parts[0] if len(rel.parts) > 1 else "general"
                raw_text = _read_document(path)
                for idx, piece in enumerate(chunk_text(raw_text)):
                    digest = hashlib.sha1(f"{rel}:{idx}:{piece[:40]}".encode("utf-8")).hexdigest()[:12]
                    chunks.append(
                        KnowledgeChunk(
                            chunk_id=f"{category}_{digest}",
                            source=path.name,
                            category=category,
                            text=piece,
                            file_path=str(rel),
                        )
                    )

        self._chunks = chunks
        self._local_index.rebuild(chunks)

        if self._backend == "chroma" and self._chroma_collection is not None:
            try:
                existing = self._chroma_collection.get()
                old_ids = existing.get("ids") or []
                if old_ids:
                    self._chroma_collection.delete(ids=old_ids)
                if chunks:
                    self._chroma_collection.upsert(
                        ids=[c.chunk_id for c in chunks],
                        documents=[c.text for c in chunks],
                        metadatas=[
                            {
                                "source": c.source,
                                "category": c.category,
                                "file_path": c.file_path,
                            }
                            for c in chunks
                        ],
                    )
            except Exception as exc:
                logger.warning("ChromaDB re-index failed (%s); continuing with local index.", exc)
                self._backend = "local"

        return len(chunks)

    def retrieve(self, query: str, top_k: int = 4) -> list[dict]:
        """Retrieve top-k relevant context passages for a question."""
        if not query.strip():
            return []

        if self._backend == "chroma" and self._chroma_collection is not None and self._chunks:
            try:
                res = self._chroma_collection.query(
                    query_texts=[query],
                    n_results=min(top_k, len(self._chunks)),
                )
                docs = (res.get("documents") or [[]])[0]
                metas = (res.get("metadatas") or [[]])[0]
                ids = (res.get("ids") or [[]])[0]
                dists = (res.get("distances") or [[]])[0]
                hits: list[dict] = []
                for idx, doc_text in enumerate(docs):
                    meta = metas[idx] if idx < len(metas) else {}
                    dist = float(dists[idx]) if idx < len(dists) else 1.0
                    score = round(1.0 / (1.0 + max(dist, 0.0)), 4)
                    hits.append(
                        {
                            "chunk_id": ids[idx] if idx < len(ids) else f"chroma_{idx}",
                            "source": meta.get("source", "unknown"),
                            "category": meta.get("category", "general"),
                            "file_path": meta.get("file_path", ""),
                            "text": doc_text,
                            "score": score,
                        }
                    )
                if hits:
                    return hits
            except Exception as exc:
                logger.warning("ChromaDB query failed (%s); using local BM25 fallback.", exc)

        return self._local_index.query(query, top_k=top_k)
