from __future__ import annotations

import html
import re
import unicodedata
from collections import Counter


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", html.unescape(text)).replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return "\n".join(line.strip() for line in text.splitlines()).strip()


def remove_repeated_margins(pages: list[str]) -> list[str]:
    """Remove identical first/last non-empty lines repeated on most pages."""
    if len(pages) < 3:
        return pages
    split = [[line for line in page.splitlines() if line.strip()] for page in pages]
    edges = [lines[0] for lines in split if lines] + [lines[-1] for lines in split if lines]
    repeated = {line for line, count in Counter(edges).items() if count >= max(3, len(pages) // 2)}
    return ["\n".join(line for line in lines if line not in repeated) for lines in split]

