from __future__ import annotations

import json
import re
from html.parser import HTMLParser
from pathlib import Path

from common.models import Document
from common.utils import checksum_bytes, stable_id
from .normalizer import normalize_text, remove_repeated_margins

PAGE_BREAK = "\f"
SUPPORTED = {".txt", ".html", ".htm", ".json", ".pdf"}


class _HTMLText(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.blocked = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style"}:
            self.blocked += 1
        if tag in {"p", "div", "br", "tr", "li", "h1", "h2", "h3", "h4"}:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style"} and self.blocked:
            self.blocked -= 1
        if tag in {"td", "th"}:
            self.parts.append(" | ")

    def handle_data(self, data: str) -> None:
        if not self.blocked:
            self.parts.append(data)


def _pdf_pages(path: Path) -> list[str]:
    try:
        from pypdf import PdfReader  # type: ignore
    except ImportError as exc:
        raise RuntimeError("PDF support requires: pip install '.[pdf]'") from exc
    return [(page.extract_text() or "") for page in PdfReader(str(path)).pages]


def _json_document(raw: bytes) -> tuple[list[str], dict]:
    value = json.loads(raw)
    if isinstance(value, list):
        return [str(x.get("text", x)) if isinstance(x, dict) else str(x) for x in value], {}
    metadata = value.get("metadata", {})
    pages = value.get("pages")
    if pages:
        return [str(x.get("text", x)) if isinstance(x, dict) else str(x) for x in pages], {**value, **metadata}
    return [str(value.get("text", ""))], {**value, **metadata}


def load_document(path: str | Path, domain: str = "finance", max_file_mb: int = 50) -> Document:
    source = Path(path)
    if source.suffix.lower() not in SUPPORTED:
        raise ValueError(f"Unsupported file type: {source.suffix}")
    raw = source.read_bytes()
    if len(raw) > max_file_mb * 1024 * 1024:
        raise ValueError(f"File exceeds {max_file_mb} MB limit")
    metadata: dict = {}
    suffix = source.suffix.lower()
    if suffix == ".pdf":
        pages = _pdf_pages(source)
    elif suffix == ".json":
        pages, metadata = _json_document(raw)
    else:
        text = raw.decode("utf-8", errors="replace")
        if suffix in {".html", ".htm"}:
            parser = _HTMLText()
            parser.feed(text)
            text = "".join(parser.parts)
        pages = text.split(PAGE_BREAK)
    pages = [normalize_text(page) for page in remove_repeated_margins(pages)]
    digest = checksum_bytes(raw)
    document_id = str(metadata.get("document_id") or stable_id(source.name, digest))
    known = {"title", "company", "document_type", "filing_date", "reporting_period", "source_url"}
    return Document(
        document_id=document_id,
        title=str(metadata.get("title") or source.stem),
        domain=str(metadata.get("domain") or domain),
        company=str(metadata.get("company", "")),
        document_type=str(metadata.get("document_type", "")),
        filing_date=str(metadata.get("filing_date", "")),
        reporting_period=str(metadata.get("reporting_period", "")),
        source_url=str(metadata.get("source_url", "")),
        local_path=str(source), checksum=digest, page_count=len(pages), pages=pages,
        metadata={k: v for k, v in metadata.items() if k not in known | {"pages", "text", "metadata"}},
    )


def discover_documents(directory: str | Path) -> list[Path]:
    return sorted(p for p in Path(directory).rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED)

