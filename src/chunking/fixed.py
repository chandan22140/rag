from __future__ import annotations

from common.models import Chunk, Document
from common.utils import stable_id, tokens
from .base import Chunker


class FixedTokenChunker(Chunker):
    def __init__(self, max_tokens: int = 512, overlap_tokens: int = 64) -> None:
        if max_tokens < 1 or overlap_tokens < 0 or overlap_tokens >= max_tokens:
            raise ValueError("Require max_tokens > overlap_tokens >= 0")
        self.max_tokens, self.overlap_tokens = max_tokens, overlap_tokens

    def chunk(self, document: Document) -> list[Chunk]:
        result: list[Chunk] = []
        step = self.max_tokens - self.overlap_tokens
        for page_number, page in enumerate(document.pages, 1):
            words = page.split()
            for offset in range(0, len(words), step):
                group = words[offset:offset + self.max_tokens]
                if not group:
                    continue
                text = " ".join(group)
                index = len(result)
                result.append(_make_chunk(document, text, text, "", page_number, index, self.max_tokens, self.overlap_tokens))
                if offset + self.max_tokens >= len(words):
                    break
        return result


def _make_chunk(document: Document, text: str, raw_text: str, section: str, page: int, index: int, size: int, overlap: int) -> Chunk:
    chunk_id = stable_id(document.document_id, "fixed", size, overlap, page, index, text)
    metadata = {"domain": document.domain, "company": document.company, "document_type": document.document_type,
                "filing_date": document.filing_date, "reporting_period": document.reporting_period, **document.metadata}
    return Chunk(chunk_id, document.document_id, text, raw_text, document.title, section=section,
                 page_start=page, page_end=page, token_count=len(tokens(text)), chunk_index=index, metadata=metadata)

