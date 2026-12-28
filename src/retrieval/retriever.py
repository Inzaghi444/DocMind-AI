from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb

from src.embeddings.embedding_model import LocalEmbeddingModel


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

        self.client = chromadb.PersistentClient(path=str(self.chroma_dir))
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert_chunks(self, chunks: list[dict[str, Any]]) -> int:
        if not chunks:
            return 0

        texts = [c["text"] for c in chunks]
        vectors = self.embedder.embed_passages(texts)

        self.collection.upsert(
            ids=[c["chunk_id"] for c in chunks],
            embeddings=vectors.tolist(),
            documents=texts,
            metadatas=[
                {
                    "document_id": str(c["document_id"]),
                    "source_file": str(c["source_file"]),
                    "page_number": int(c["page_number"]),
                    "chunk_index": int(c["chunk_index"]),
                }
                for c in chunks
            ],
        )
        return len(chunks)

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 3,
        document_id: str | None = None,
    ) -> list[RetrievedChunk]:
        q_vec = self.embedder.embed_queries([query])[0]
        where = {"document_id": document_id} if document_id else None

        res = self.collection.query(
            query_embeddings=[q_vec.tolist()],
            n_results=top_k,
            where=where,
        )

        ids = res.get("ids", [[]])[0]
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]

        results: list[RetrievedChunk] = []
        for cid, doc, meta, dist in zip(ids, docs, metas, dists):
            d = float(dist)
            results.append(
                RetrievedChunk(
                    chunk_id=str(cid),
                    document_id=str(meta.get("document_id", "")),
                    source_file=str(meta.get("source_file", "")),
                    page_number=int(meta.get("page_number", 0)),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    text=str(doc or ""),
                    distance=d,
                    similarity=max(0.0, 1.0 - d),
                )
            )
        return results
