from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

from common.models import Chunk, RetrievedChunk
from common.utils import metadata_matches, tokens
from .sparse_index import _result


class HashEmbedder:
    """Deterministic signed feature hashing baseline requiring no model download."""
    def __init__(self, dimensions: int = 384, normalize: bool = True) -> None:
        self.dimensions, self.normalize = dimensions, normalize

    def embed(self, texts: list[str], batch_size: int = 64) -> list[list[float]]:
        return [self._one(text) for start in range(0, len(texts), batch_size) for text in texts[start:start + batch_size]]

    def _one(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        words = tokens(text)
        features = words + [f"{a}_{b}" for a, b in zip(words, words[1:])]
        for feature in features:
            raw = hashlib.blake2b(feature.encode(), digest_size=8).digest()
            number = int.from_bytes(raw)
            vector[number % self.dimensions] += 1.0 if number & 1 else -1.0
        norm = math.sqrt(sum(x * x for x in vector))
        return [x / norm for x in vector] if self.normalize and norm else vector


class DenseIndex:
    def __init__(self, chunks: list[Chunk], embedder: HashEmbedder | None = None, vectors: list[list[float]] | None = None) -> None:
        self.chunks = chunks
        self.embedder = embedder or HashEmbedder()
        self.vectors = vectors or self.embedder.embed([f"{c.title} {c.section} {c.text}" for c in chunks])

    def search(self, query: str, top_k: int = 10, filters: dict[str, Any] | None = None) -> list[RetrievedChunk]:
        query_vector = self.embedder.embed([query])[0]
        scored = []
        for chunk, vector in zip(self.chunks, self.vectors):
            if not metadata_matches({"document_id": chunk.document_id, **chunk.metadata}, filters): continue
            score = sum(a * b for a, b in zip(query_vector, vector))
            if score > 0: scored.append((score, chunk))
        scored.sort(key=lambda pair: (-pair[0], pair[1].chunk_id))
        return [_result(chunk, score, rank, "dense") for rank, (score, chunk) in enumerate(scored[:top_k], 1)]

