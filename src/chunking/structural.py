from __future__ import annotations

import re
from common.models import Chunk, Document
from common.utils import tokens
from .base import Chunker
from .fixed import _make_chunk

MARKED_HEADING = re.compile(r"^(?:#{1,6}\s+.+|(?:item|section)\s+\d+[A-Za-z.]?.*)$", re.I)


def _is_heading(block: str) -> bool:
    if len(block.splitlines()) != 1 or len(tokens(block)) > 20:
        return False
    letters = [character for character in block if character.isalpha()]
    return bool(MARKED_HEADING.match(block) or (letters and all(character.isupper() for character in letters)))


class StructuralChunker(Chunker):
    def __init__(self, max_tokens: int = 512, overlap_tokens: int = 64) -> None:
        self.max_tokens, self.overlap_tokens = max_tokens, overlap_tokens

    def chunk(self, document: Document) -> list[Chunk]:
        result: list[Chunk] = []
        section = ""
        for page_number, page in enumerate(document.pages, 1):
            blocks = [x.strip() for x in re.split(r"\n\s*\n", page) if x.strip()]
            current: list[str] = []
            count = 0
            for block in blocks:
                if _is_heading(block):
                    section = block.lstrip("# ")
                    continue
                block_count = len(tokens(block))
                if current and count + block_count > self.max_tokens:
                    self._append(result, document, "\n\n".join(current), section, page_number)
                    overlap = " ".join("\n\n".join(current).split()[-self.overlap_tokens:]) if self.overlap_tokens else ""
                    current, count = ([overlap] if overlap else []), len(tokens(overlap))
                if block_count > self.max_tokens:
                    words = block.split()
                    step = max(1, self.max_tokens - self.overlap_tokens)
                    for offset in range(0, len(words), step):
                        self._append(result, document, " ".join(words[offset:offset + self.max_tokens]), section, page_number)
                        if offset + self.max_tokens >= len(words): break
                else:
                    current.append(block); count += block_count
            if current:
                self._append(result, document, "\n\n".join(current), section, page_number)
        return result

    def _append(self, result: list[Chunk], document: Document, text: str, section: str, page: int) -> None:
        if text.strip():
            result.append(_make_chunk(document, text, text, section, page, len(result), self.max_tokens, self.overlap_tokens))
