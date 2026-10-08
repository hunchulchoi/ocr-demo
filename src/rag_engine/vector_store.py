"""
LanceDB Vector Store integration for Structured Chunks.
Provides embedded storage, schema indexing, and semantic similarity search.

Falls back to an in-memory NumPy store on CPUs without AVX2
(pre-Haswell), where the lancedb wheel crashes with SIGILL.
"""

from typing import List, Dict, Any, Optional
import os
import numpy as np

from .chunker import StructuredChunk


def _supports_avx2() -> bool:
    try:
        with open("/proc/cpuinfo") as f:
            return "avx2" in f.read().lower()
    except OSError:
        return True


if _supports_avx2():
    try:
        import lancedb
        import pyarrow as pa
    except ImportError:
        lancedb = None
else:
    lancedb = None


def simple_embedding_function(text: str, dim: int = 128) -> List[float]:
    """
    Zero-external-dependency deterministic embedding generator for local tests & benchmarks.
    Produces stable unit-normalized dense vectors based on n-gram token hashes.
    """
    vec = np.zeros(dim, dtype=np.float32)
    words = text.lower().split()
    if not words:
        return vec.tolist()

    for w in words:
        h = hash(w) % dim
        vec[h] += 1.0

    # L2 normalize
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec.tolist()


class LanceVectorStore:
    """
    LanceDB-backed lightweight vector database for RAG document chunks.
    On hosts without AVX2, transparently falls back to an in-memory store.
    """

    def __init__(self, db_uri: str = "./data/lancedb", table_name: str = "document_chunks"):
        os.makedirs(db_uri, exist_ok=True)
        self.table_name = table_name
        self._records: List[Dict[str, Any]] = []
        self.db = None
        self.table = None
        if lancedb is not None:
            self.db = lancedb.connect(db_uri)
            self._init_table()

    def _init_table(self):
        schema = pa.schema([
            pa.field("chunk_id", pa.string()),
            pa.field("doc_id", pa.string()),
            pa.field("page_number", pa.int32()),
            pa.field("breadcrumb", pa.string()),
            pa.field("content_type", pa.string()),
            pa.field("raw_content", pa.string()),
            pa.field("enriched_text", pa.string()),
            pa.field("vector", pa.list_(pa.float32(), 128))
        ])

        try:
            self.table = self.db.open_table(self.table_name)
        except Exception:
            self.table = self.db.create_table(self.table_name, schema=schema, mode="create")

    def add_chunks(self, chunks: List[StructuredChunk]):
        """
        Embed and insert StructuredChunks into the vector store.
        """
        records = []
        for c in chunks:
            vector = simple_embedding_function(c.enriched_text)
            records.append({
                "chunk_id": c.chunk_id,
                "doc_id": c.doc_id,
                "page_number": c.page_number,
                "breadcrumb": " > ".join(c.breadcrumb),
                "content_type": c.content_type,
                "raw_content": c.raw_content,
                "enriched_text": c.enriched_text,
                "vector": vector
            })

        if not records:
            return
        if self.table is not None:
            self.table.add(records)
        else:
            self._records.extend(records)

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Semantic vector search against stored document chunks.
        """
        query_vec = simple_embedding_function(query)
        if self.table is not None:
            return self.table.search(query_vec).limit(top_k).to_list()

        q = np.asarray(query_vec, dtype=np.float32)
        scored = []
        for r in self._records:
            v = np.asarray(r["vector"], dtype=np.float32)
            sim = float(np.dot(q, v))
            scored.append((sim, r))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [{**r, "_distance": 1.0 - sim} for sim, r in scored[:top_k]]

    def count(self) -> int:
        if self.table is not None:
            return self.table.count_rows()
        return len(self._records)

    def clear(self):
        self._records = []
        if self.db is None:
            return
        try:
            self.db.drop_table(self.table_name)
        except Exception:
            pass
        self._init_table()
