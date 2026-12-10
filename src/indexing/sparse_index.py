from __future__ import annotations

import math
from collections import Counter
from typing import Any

from common.models import Chunk, RetrievedChunk
from common.utils import metadata_matches, tokens


class SparseIndex:
    def __init__(self, chunks: list[Chunk], *, k1: float = 1.5, b: float = 0.75,
                 title_weight: float = 2.0, section_weight: float = 1.5) -> None:
        self.chunks, self.k1, self.b = chunks, k1, b
        self.weights = (title_weight, section_weight)
        self.doc_tokens = [tokens(c.text) for c in chunks]
        self.lengths = [len(x) for x in self.doc_tokens]
        self.avg_length = sum(self.lengths) / len(self.lengths) if self.lengths else 1.0
        self.term_frequencies = [Counter(x) for x in self.doc_tokens]
        document_frequency = Counter(term for terms in self.term_frequencies for term in terms)
        size = max(1, len(chunks))
        self.idf = {term: math.log(1 + (size - freq + 0.5) / (freq + 0.5)) for term, freq in document_frequency.items()}

    def search(self, query: str, top_k: int = 10, filters: dict[str, Any] | None = None) -> list[RetrievedChunk]:
        query_terms = tokens(query)
        phrases = [tokens(x) for x in __import__("re").findall(r'"([^"]+)"', query)]
        scored = []
        for i, chunk in enumerate(self.chunks):
            combined_meta = {"document_id": chunk.document_id, **chunk.metadata}
            if not metadata_matches(combined_meta, filters): continue
            score = 0.0
            for term in query_terms:
                freq = self.term_frequencies[i].get(term, 0)
                if freq:
                    denominator = freq + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_length)
                    score += self.idf.get(term, 0.0) * freq * (self.k1 + 1) / denominator
                score += self.weights[0] * self.idf.get(term, 0.0) * tokens(chunk.title).count(term)
                score += self.weights[1] * self.idf.get(term, 0.0) * tokens(chunk.section).count(term)
            body = tokens(chunk.text)
            for phrase in phrases:
                if phrase and any(body[j:j + len(phrase)] == phrase for j in range(len(body) - len(phrase) + 1)):
                    score += sum(self.idf.get(term, 0.0) for term in phrase)
            if score > 0: scored.append((score, chunk))
        scored.sort(key=lambda pair: (-pair[0], pair[1].chunk_id))
        return [_result(chunk, score, rank, "bm25") for rank, (score, chunk) in enumerate(scored[:top_k], 1)]


def _result(chunk: Chunk, score: float, rank: int, retriever: str) -> RetrievedChunk:
    return RetrievedChunk(chunk.chunk_id, chunk.document_id, chunk.text, float(score), rank, retriever,
                          chunk.page_start, chunk.page_end, chunk.title, chunk.section, dict(chunk.metadata))

