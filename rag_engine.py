"""
RAG engine using FAISS + Ollama embeddings.

Supports:
  - Chunking & embedding any PDF, TXT, or MD file into the persistent KB
  - Incremental KB updates (add new books without rebuilding from scratch)
  - KB manifest: tracks which files are indexed, their chunk counts, dates
  - Per-session report indexing for the uploaded patient report
  - Semantic retrieval from report index and/or KB index
"""

import os
import io
import json
import pickle
import hashlib
import numpy as np
from datetime import datetime
from typing import List, Dict, Any, Tuple, Optional, Callable

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False

try:
    from sentence_transformers import SentenceTransformer
    ST_AVAILABLE = True
except ImportError:
    ST_AVAILABLE = False

# Default local embedding model (runs in-process, no Ollama needed)
# Options (tradeoff speed vs accuracy):
#   "all-MiniLM-L6-v2"        — 384-dim, very fast, good quality  ✅ default
#   "BAAI/bge-base-en-v1.5"   — 768-dim, better accuracy
#   "BAAI/bge-large-en-v1.5"  — 1024-dim, best accuracy, slower
DEFAULT_EMBED_MODEL = "all-MiniLM-L6-v2"
EMBED_DIM        = 384   # default for all-MiniLM-L6-v2; overridden at runtime
EMBED_DIM_MAP    = {
    "all-MiniLM-L6-v2":       384,
    "BAAI/bge-base-en-v1.5":  768,
    "BAAI/bge-large-en-v1.5": 1024,
}
KB_INDEX_PATH    = "medical_kb.faiss"
KB_META_PATH     = "medical_kb_meta.pkl"
KB_MANIFEST_PATH = "medical_kb_manifest.json"
CHUNK_SIZE       = 500
CHUNK_OVERLAP    = 100

# Singleton model cache — load once, reuse across calls
_st_model_cache: Dict[str, Any] = {}

def get_st_model(model_name: str) -> Any:
    """Load (and cache) a SentenceTransformer model."""
    if model_name not in _st_model_cache:
        print(f"[RAG] Loading embedding model '{model_name}'...")
        _st_model_cache[model_name] = SentenceTransformer(model_name)
        print(f"[RAG] Model loaded.")
    return _st_model_cache[model_name]


# ── Text extraction ───────────────────────────────────────────────────────────
def extract_text_from_bytes(file_bytes: bytes, filename: str) -> str:
    """Extract plain text from PDF, TXT, or MD bytes."""
    fname = filename.lower()

    if fname.endswith(".pdf"):
        return _extract_pdf_bytes(file_bytes)
    elif fname.endswith((".txt", ".md")):
        return file_bytes.decode("utf-8", errors="ignore")
    else:
        raise ValueError(f"Unsupported file type: {filename}. Use PDF, TXT, or MD.")


def _extract_pdf_bytes(file_bytes: bytes) -> str:
    """Extract text from PDF bytes using pdfplumber with pypdf fallback."""
    # Try pdfplumber first — better table/layout handling
    try:
        import pdfplumber
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            pages_text = []
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    pages_text.append(text)
                # Also capture tables as pipe-separated rows
                for table in page.extract_tables():
                    for row in table:
                        if row:
                            pages_text.append(" | ".join(str(c) if c else "" for c in row))
            result = "\n".join(pages_text)
            if result.strip():
                return result
    except Exception:
        pass

    # Fallback: pypdf
    try:
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(file_bytes))
        texts = [p.extract_text() for p in reader.pages if p.extract_text()]
        result = "\n".join(texts)
        if result.strip():
            return result
    except Exception:
        pass

    raise ValueError("Could not extract text from PDF. It may be a scanned/image-only PDF.")


# ── Text chunking ─────────────────────────────────────────────────────────────
def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> List[Dict[str, Any]]:
    """Split text into overlapping word-based chunks."""
    chunks = []
    words = text.split()
    current_words: List[str] = []
    current_chars = 0
    chunk_idx = 0

    for word in words:
        current_words.append(word)
        current_chars += len(word) + 1

        if current_chars >= chunk_size:
            chunks.append({"chunk_id": chunk_idx, "text": " ".join(current_words), "char_count": current_chars})
            chunk_idx += 1

            # Roll back to keep overlap
            overlap_words: List[str] = []
            overlap_chars = 0
            for w in reversed(current_words):
                overlap_chars += len(w) + 1
                overlap_words.insert(0, w)
                if overlap_chars >= overlap:
                    break
            current_words = overlap_words
            current_chars = overlap_chars

    if current_words:
        chunks.append({"chunk_id": chunk_idx, "text": " ".join(current_words), "char_count": current_chars})

    return chunks


def file_hash(file_bytes: bytes) -> str:
    """MD5 hash of file bytes — used to detect duplicates."""
    return hashlib.md5(file_bytes).hexdigest()


# ── Local embeddings via sentence-transformers ───────────────────────────────
def get_embeddings_batch(
    texts: List[str],
    model_name: str = DEFAULT_EMBED_MODEL,
    batch_size: int = 64,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> List[np.ndarray]:
    """
    Embed texts using a local SentenceTransformer model.
    Runs entirely in-process — no HTTP calls, no Ollama needed.
    GPU is used automatically if available (torch CUDA).
    """
    if not ST_AVAILABLE:
        raise ImportError(
            "sentence-transformers not installed. Run: pip install sentence-transformers"
        )

    model = get_st_model(model_name)
    all_embeddings = []
    total = len(texts)

    for start in range(0, total, batch_size):
        batch = texts[start : start + batch_size]
        vecs = model.encode(batch, convert_to_numpy=True, show_progress_bar=False)
        all_embeddings.extend(vecs)

        done = min(start + batch_size, total)
        if progress_callback:
            progress_callback(done, total, f"Embedding {done}/{total} chunks...")

    return [v.astype(np.float32) for v in all_embeddings]


def get_embedding_single(text: str, model_name: str = DEFAULT_EMBED_MODEL) -> np.ndarray:
    """Embed a single text (used for query embedding at retrieval time)."""
    model = get_st_model(model_name)
    return model.encode(text, convert_to_numpy=True).astype(np.float32)



class FAISSIndex:
    """Inner-product FAISS index (cosine similarity via L2-normalised vectors)."""

    def __init__(self, dim: int = EMBED_DIM):
        if not FAISS_AVAILABLE:
            raise ImportError("faiss-cpu not installed. Run: pip install faiss-cpu")
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)
        self.metadata: List[Dict[str, Any]] = []

    def add(self, embeddings: List[np.ndarray], metadata: List[Dict[str, Any]]):
        if not embeddings:
            return
        matrix = np.stack(embeddings).astype(np.float32)
        faiss.normalize_L2(matrix)
        self.index.add(matrix)
        self.metadata.extend(metadata)

    def search(self, query_emb: np.ndarray, top_k: int = 5) -> List[Tuple[float, Dict[str, Any]]]:
        if self.index.ntotal == 0:
            return []
        q = query_emb.reshape(1, -1).astype(np.float32)
        faiss.normalize_L2(q)
        scores, indices = self.index.search(q, min(top_k, self.index.ntotal))
        return [
            (float(s), self.metadata[i])
            for s, i in zip(scores[0], indices[0])
            if i >= 0 and i < len(self.metadata)
        ]

    def save(self, index_path: str, meta_path: str):
        faiss.write_index(self.index, index_path)
        with open(meta_path, "wb") as f:
            pickle.dump(self.metadata, f)

    @classmethod
    def load(cls, index_path: str, meta_path: str) -> "FAISSIndex":
        obj = cls.__new__(cls)
        obj.index = faiss.read_index(index_path)
        with open(meta_path, "rb") as f:
            obj.metadata = pickle.load(f)
        obj.dim = obj.index.d
        return obj

    @property
    def total(self) -> int:
        return self.index.ntotal


# ── KB Manifest ───────────────────────────────────────────────────────────────
def load_manifest() -> Dict[str, Any]:
    """Load the KB manifest (tracks which files are indexed)."""
    if os.path.exists(KB_MANIFEST_PATH):
        try:
            with open(KB_MANIFEST_PATH) as f:
                return json.load(f)
        except Exception:
            pass
    return {"files": {}, "total_chunks": 0, "created_at": None, "updated_at": None}


def save_manifest(manifest: Dict[str, Any]):
    manifest["updated_at"] = datetime.now().isoformat()
    with open(KB_MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2)


# ── Main RAG Engine ───────────────────────────────────────────────────────────
class MedicalRAGEngine:
    """
    Full RAG engine with:
      - report_index : in-memory, per-session, for the uploaded patient report
      - kb_index     : persistent FAISS index built from medical books/PDFs
    Embeddings are generated locally via sentence-transformers (no Ollama needed).
    """

    def __init__(
        self,
        ollama_url: str = "",          # kept for LLM calls in graph.py; not used for embeddings
        embed_model: str = DEFAULT_EMBED_MODEL,
        embed_workers: int = 8,        # unused now (batch handles parallelism internally)
        batch_size: int = 64,          # chunks per sentence-transformers batch
    ):
        self.ollama_url = ollama_url   # still passed around but not used for embedding
        self.embed_model = embed_model
        self.batch_size = batch_size
        self.report_index: Optional[FAISSIndex] = None
        self.kb_index: Optional[FAISSIndex] = self._load_kb()

    # ── Availability check ────────────────────────────────────────────────────
    def check_embed_available(self) -> bool:
        """Check if sentence-transformers and the model are available."""
        if not ST_AVAILABLE:
            return False
        try:
            get_st_model(self.embed_model)
            return True
        except Exception:
            return False

    # ── Index the patient report (per-session) ────────────────────────────────
    def index_report(self, text: str, source: str = "report") -> int:
        """Chunk and embed the uploaded report into an in-memory FAISS index."""
        chunks = chunk_text(text)
        if not chunks:
            return 0

        texts = [c["text"] for c in chunks]
        embeddings_raw = get_embeddings_batch(texts, self.embed_model, self.batch_size)

        embeddings, meta = [], []
        for chunk, emb in zip(chunks, embeddings_raw):
            if emb is not None:
                embeddings.append(emb)
                meta.append({
                    "source": source,
                    "chunk_id": chunk["chunk_id"],
                    "text": chunk["text"],
                    "type": "report",
                })

        if embeddings:
            self.report_index = FAISSIndex(dim=len(embeddings[0]))
            self.report_index.add(embeddings, meta)

        return len(embeddings)

    # ── Add a single document/book to the persistent KB ──────────────────────
    def add_document_to_kb(
        self,
        file_bytes: bytes,
        filename: str,
        category: str = "medical_reference",
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> Dict[str, Any]:
        """
        Extract, chunk, embed, and add a file to the persistent KB.
        Skips if the file (by MD5 hash) is already in the KB.

        progress_callback(current_chunk, total_chunks, status_message)

        Returns a result dict with keys: filename, chunks_added, skipped, error
        """
        manifest = load_manifest()
        fhash = file_hash(file_bytes)

        # Duplicate check
        if fhash in manifest["files"]:
            return {
                "filename": filename,
                "chunks_added": 0,
                "skipped": True,
                "reason": "Already indexed (same file hash found in KB)",
                "error": None,
            }

        # Extract text
        try:
            text = extract_text_from_bytes(file_bytes, filename)
        except Exception as e:
            return {"filename": filename, "chunks_added": 0, "skipped": False, "error": str(e)}

        if not text.strip():
            return {"filename": filename, "chunks_added": 0, "skipped": False, "error": "No text could be extracted"}

        # Chunk
        chunks = chunk_text(text)
        if not chunks:
            return {"filename": filename, "chunks_added": 0, "skipped": False, "error": "No chunks generated"}

        # Embed all chunks via local sentence-transformers (fast, no HTTP calls)
        texts = [c["text"] for c in chunks]
        embeddings_raw = get_embeddings_batch(
            texts,
            model_name=self.embed_model,
            batch_size=self.batch_size,
            progress_callback=progress_callback,
        )

        embeddings, meta = [], []
        for chunk, emb in zip(chunks, embeddings_raw):
            if emb is not None:
                embeddings.append(emb)
                meta.append({
                    "source": filename,
                    "category": category,
                    "chunk_id": chunk["chunk_id"],
                    "text": chunk["text"],
                    "type": "kb",
                    "file_hash": fhash,
                })

        if not embeddings:
            return {"filename": filename, "chunks_added": 0, "skipped": False, "error": "All embeddings failed"}

        # Add to KB index (create if first time)
        if self.kb_index is None:
            self.kb_index = FAISSIndex(dim=len(embeddings[0]))

        self.kb_index.add(embeddings, meta)
        self.kb_index.save(KB_INDEX_PATH, KB_META_PATH)

        # Update manifest
        manifest["files"][fhash] = {
            "filename": filename,
            "category": category,
            "chunks": len(embeddings),
            "pages_approx": len(text) // 2000,
            "added_at": datetime.now().isoformat(),
            "file_size_kb": round(len(file_bytes) / 1024, 1),
        }
        manifest["total_chunks"] = sum(f["chunks"] for f in manifest["files"].values())
        if not manifest.get("created_at"):
            manifest["created_at"] = datetime.now().isoformat()
        save_manifest(manifest)

        return {
            "filename": filename,
            "chunks_added": len(embeddings),
            "total_kb_chunks": self.kb_index.total,
            "skipped": False,
            "error": None,
        }

    # ── Remove a document from KB ─────────────────────────────────────────────
    def remove_document_from_kb(self, file_hash_to_remove: str) -> bool:
        """
        Remove all chunks belonging to a file hash from the KB.
        Rebuilds the FAISS index without those chunks.
        """
        if self.kb_index is None:
            return False

        # Filter out chunks from this file
        keep_meta = [m for m in self.kb_index.metadata if m.get("file_hash") != file_hash_to_remove]

        if len(keep_meta) == len(self.kb_index.metadata):
            return False  # Nothing to remove

        # Rebuild index from remaining metadata (we need to re-embed — so we
        # re-search for them in the existing index by rebuilding from stored vectors)
        # Simpler: rebuild from existing metadata texts
        if not keep_meta:
            # Remove all files
            if os.path.exists(KB_INDEX_PATH):
                os.remove(KB_INDEX_PATH)
            if os.path.exists(KB_META_PATH):
                os.remove(KB_META_PATH)
            self.kb_index = None
        else:
            # Re-embed kept chunks
            embeddings = []
            valid_meta = []
            for m in keep_meta:
                emb = get_embedding_single(m["text"], self.embed_model)
                if emb is not None:
                    embeddings.append(emb)
                    valid_meta.append(m)

            if embeddings:
                new_index = FAISSIndex(dim=len(embeddings[0]))
                new_index.add(embeddings, valid_meta)
                new_index.save(KB_INDEX_PATH, KB_META_PATH)
                self.kb_index = new_index

        # Update manifest
        manifest = load_manifest()
        if file_hash_to_remove in manifest["files"]:
            del manifest["files"][file_hash_to_remove]
            manifest["total_chunks"] = sum(f["chunks"] for f in manifest["files"].values())
            save_manifest(manifest)

        return True

    # ── Retrieval ─────────────────────────────────────────────────────────────
    def retrieve(self, query: str, top_k: int = 4, source: str = "both") -> str:
        """
        Retrieve top-k relevant chunks and return as a formatted context string.
        source: 'report' | 'kb' | 'both'
        """
        try:
            query_emb = get_embedding_single(query, self.embed_model)
        except Exception as e:
            print(f"[RAG] Query embedding failed: {e}")
            return ""

        results = []

        if source in ("report", "both") and self.report_index and self.report_index.total > 0:
            results.extend(self.report_index.search(query_emb, top_k=top_k))

        if source in ("kb", "both") and self.kb_index and self.kb_index.total > 0:
            results.extend(self.kb_index.search(query_emb, top_k=max(2, top_k // 2)))

        # Sort by score, deduplicate
        results.sort(key=lambda x: x[0], reverse=True)
        seen, parts = set(), []
        for score, meta in results:
            text = meta.get("text", "")
            h = hashlib.md5(text.encode()).hexdigest()
            if h not in seen and score > 0.1:
                seen.add(h)
                label = meta.get("source", "doc")
                parts.append(f"[{label}]\n{text}")

        return "\n\n".join(parts)

    # ── Load KB from disk ─────────────────────────────────────────────────────
    def _load_kb(self) -> Optional[FAISSIndex]:
        if FAISS_AVAILABLE and os.path.exists(KB_INDEX_PATH) and os.path.exists(KB_META_PATH):
            try:
                return FAISSIndex.load(KB_INDEX_PATH, KB_META_PATH)
            except Exception as e:
                print(f"[RAG] Could not load KB: {e}")
        return None

    # ── KB stats ──────────────────────────────────────────────────────────────
    @property
    def kb_total_chunks(self) -> int:
        return self.kb_index.total if self.kb_index else 0

    @property
    def kb_manifest(self) -> Dict[str, Any]:
        return load_manifest()
