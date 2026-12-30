from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Any

import chromadb
import numpy as np

from src.embeddings.embedding_model import LocalEmbeddingModel

DEFAULT_MIN_SIMILARITY = 0.25


@dataclass
class RetrievedChunk:
    chunk_id: str
    document_id: str
    source_file: str
    page_number: int
    chunk_index: int
    text: str
    distance: float
    similarity: float
    section: str = ""


class DocMindRetriever:
    def __init__(
        self,
        chroma_dir: Path | str,
        collection_name: str = "docmind_chunks",
        embedder: LocalEmbeddingModel | None = None,
    ) -> None:
        self.chroma_dir = Path(chroma_dir)
        self.collection_name = collection_name
        self.embedder = embedder or LocalEmbeddingModel()
        # SentenceTransformer.encode dan Chroma tidak serentak aman dipanggil
        # dari banyak thread; serialisasi seluruh akses ke model + collection.
        self._lock = threading.RLock()

        self.client = chromadb.PersistentClient(path=str(self.chroma_dir))
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        with self._lock:
            return self.collection.count()

    def upsert_chunks(self, chunks: list[dict[str, Any]]) -> int:
        if not chunks:
            return 0

        texts = [c["text"] for c in chunks]
        metadatas = []
        for c in chunks:
            metadata = {
                "document_id": str(c["document_id"]),
                "source_file": str(c["source_file"]),
                "page_number": int(c["page_number"]),
                "chunk_index": int(c["chunk_index"]),
            }
            section = str(c.get("section") or "").strip()
            if section:
                metadata["section"] = section
            metadatas.append(metadata)
        ids = [c["chunk_id"] for c in chunks]

        with self._lock:
            vectors = self.embedder.embed_passages(texts)
            self.collection.upsert(
                ids=ids,
                embeddings=vectors.tolist(),
                documents=texts,
                metadatas=metadatas,
            )
        return len(chunks)

    def delete_document(self, document_id: str) -> int:
        """Hapus semua chunk milik satu dokumen; mengembalikan jumlah chunk terhapus."""
        with self._lock:
            existing = self.collection.get(
                where={"document_id": document_id},
                include=[],
            )
            ids = list(existing.get("ids") or [])
            if ids:
                self.collection.delete(ids=ids)
            return len(ids)

    def list_documents(self) -> list[dict[str, Any]]:
        """Ringkas semua dokumen yang tersimpan di collection.

        Mengembalikan daftar `{document_id, source_file, pages, chunks}` diurutkan
        berdasarkan nama file. `pages` = jumlah halaman unik yang punya chunk.
        """
        with self._lock:
            res = self.collection.get(include=["metadatas"])
        metas = res.get("metadatas") or []

        stats: dict[str, dict[str, Any]] = {}
        for meta in metas:
            did = str(meta.get("document_id") or "")
            if not did:
                continue
            item = stats.setdefault(
                did,
                {
                    "document_id": did,
                    "source_file": str(meta.get("source_file") or ""),
                    "pages": set(),
                    "chunks": 0,
                },
            )
            item["chunks"] += 1
            item["pages"].add(int(meta.get("page_number", 0)))

        documents = [
            {
                "document_id": item["document_id"],
                "source_file": item["source_file"],
                "pages": len(item["pages"]),
                "chunks": item["chunks"],
            }
            for item in stats.values()
        ]
        documents.sort(key=lambda d: (d["source_file"].casefold(), d["document_id"]))
        return documents

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 3,
        document_id: str | None = None,
        min_similarity: float = DEFAULT_MIN_SIMILARITY,
    ) -> list[RetrievedChunk]:
        where = {"document_id": document_id} if document_id else None

        with self._lock:
            available = self.collection.count()
            if available == 0:
                return []
            q_vec = self.embedder.embed_queries([query])[0]
            res = self.collection.query(
                query_embeddings=[q_vec.tolist()],
                n_results=min(top_k, available),
                where=where,
            )

        ids = res.get("ids", [[]])[0]
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]

        results: list[RetrievedChunk] = []
        for cid, doc, meta, dist in zip(ids, docs, metas, dists):
            d = float(dist)
            similarity = max(0.0, 1.0 - d)
            if similarity < min_similarity:
                continue
            results.append(
                RetrievedChunk(
                    chunk_id=str(cid),
                    document_id=str(meta.get("document_id", "")),
                    source_file=str(meta.get("source_file", "")),
                    page_number=int(meta.get("page_number", 0)),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    text=str(doc or ""),
                    distance=d,
                    similarity=similarity,
                    section=str(meta.get("section") or ""),
                )
            )
        return results

    def get_document_chunks(
        self,
        document_id: str,
        *,
        query: str | None = None,
    ) -> list[RetrievedChunk]:
        """Ambil semua chunk milik satu dokumen, urut `chunk_index`.

        Dipakai jalur ringkasan dokumen untuk menemukan bagian struktural
        (abstrak, pendahuluan) tanpa bergantung pada skor kemiripan query.
        Bila `query` diberikan, tiap chunk diberi skor cosine ke query agar
        sumber tetap menampilkan kemiripan yang wajar.
        """
        with self._lock:
            include = ["documents", "metadatas"]
            if query is not None:
                include.append("embeddings")
            res = self.collection.get(
                where={"document_id": document_id},
                include=include,  # type: ignore[arg-type]
            )
            q_vec = self.embedder.embed_queries([query])[0] if query is not None else None

        ids = res.get("ids") or []
        docs = res.get("documents") or []
        metas = res.get("metadatas") or []
        embeddings = res.get("embeddings") if query is not None else None

        results: list[RetrievedChunk] = []
        for i, (cid, doc, meta) in enumerate(zip(ids, docs, metas)):
            similarity = 0.0
            if query is not None and q_vec is not None and embeddings is not None:
                raw_vec = embeddings[i]
                if raw_vec is not None:
                    vec = np.asarray(raw_vec, dtype=np.float32)
                    q = np.asarray(q_vec, dtype=np.float32)
                    denom = float(np.linalg.norm(vec) * np.linalg.norm(q))
                    if denom > 0:
                        similarity = max(0.0, min(1.0, float(np.dot(vec, q) / denom)))
            results.append(
                RetrievedChunk(
                    chunk_id=str(cid),
                    document_id=str(meta.get("document_id", "")),
                    source_file=str(meta.get("source_file", "")),
                    page_number=int(meta.get("page_number", 0)),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    text=str(doc or ""),
                    distance=1.0 - similarity,
                    similarity=similarity,
                    section=str(meta.get("section") or ""),
                )
            )
        results.sort(key=lambda c: c.chunk_index)
        return results
