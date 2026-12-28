from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from sentence_transformers import SentenceTransformer

DEFAULT_EMBEDDING_MODEL = "intfloat/multilingual-e5-small"


@dataclass
class EmbeddingConfig:
    model_name: str = DEFAULT_EMBEDDING_MODEL
    device: str | None = None  # None -> auto (cuda jika tersedia, fallback cpu)
    batch_size: int = 32
    normalize_embeddings: bool = True


class LocalEmbeddingModel:
    def __init__(self, config: EmbeddingConfig | None = None) -> None:
        self.config = config or EmbeddingConfig()
        self.model = SentenceTransformer(
            self.config.model_name,
            device=self.config.device,
        )

    @staticmethod
    def _add_prefix(texts: Iterable[str], prefix: str) -> list[str]:
        return [f"{prefix}{t.strip()}" for t in texts]

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        prefixed = self._add_prefix(texts, "passage: ")
        vectors = self.model.encode(
            prefixed,
            batch_size=self.config.batch_size,
            normalize_embeddings=self.config.normalize_embeddings,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_queries(self, queries: list[str]) -> np.ndarray:
        if not queries:
            return np.empty((0, 0), dtype=np.float32)
        prefixed = self._add_prefix(queries, "query: ")
        vectors = self.model.encode(
            prefixed,
            batch_size=self.config.batch_size,
            normalize_embeddings=self.config.normalize_embeddings,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)
