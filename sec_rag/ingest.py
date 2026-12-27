"""Document loading and structure-aware chunking for PDF, Markdown, and text."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass
class Chunk:
    chunk_id: str
    text: str
    source: str
    page: int
    chunk_index: int
    section: str = ""

    def to_metadata(self) -> dict[str, str | int]:
        return {
            "source": self.source,
            "page": self.page,
            "chunk_index": self.chunk_index,
            "section": self.section,
        }


def _clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _extract_heading(text: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            return stripped.lstrip("#").strip()[:120]
    return ""


def chunk_text(
    text: str,
    source: str,
    page: int = 1,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[Chunk]:
    """Split text into overlapping chunks, preferring paragraph and sentence boundaries."""
    cleaned = _clean_text(text)
    if not cleaned:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
    chunks: list[Chunk] = []
    current = ""
    current_section = ""
    idx = 0

    def flush(buf: str, section: str) -> None:
        nonlocal idx
        buf = buf.strip()
        if not buf:
            return
        digest = hashlib.sha256(f"{source}:{page}:{idx}:{buf}".encode("utf-8")).hexdigest()[:16]
        chunks.append(
            Chunk(
                chunk_id=f"{Path(source).stem}-{page}-{idx}-{digest}",
                text=buf,
                source=source,
                page=page,
                chunk_index=idx,
                section=section,
            )
        )
        idx += 1

    for para in paragraphs:
        heading = _extract_heading(para)
        if heading:
            current_section = heading

        if len(current) + len(para) + 2 <= chunk_size:
            current = f"{current}\n\n{para}".strip() if current else para
        else:
            if current:
                flush(current, current_section)
                overlap = current[-chunk_overlap:] if chunk_overlap > 0 else ""
                current = f"{overlap}\n\n{para}".strip() if overlap else para
            else:
                # Single paragraph larger than chunk_size: slice with overlap
                step = max(1, chunk_size - chunk_overlap)
                for start in range(0, len(para), step):
                    piece = para[start : start + chunk_size]
                    flush(piece, current_section)
                current = ""

    if current:
        flush(current, current_section)

    return chunks


def load_file(path: Path, chunk_size: int = 800, chunk_overlap: int = 150) -> list[Chunk]:
    """Load a .md, .txt, or .pdf file into chunks."""
    suffix = path.suffix.lower()
    source = path.name

    if suffix in {".md", ".txt"}:
        text = path.read_text(encoding="utf-8", errors="ignore")
        return chunk_text(text, source=source, page=1, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        all_chunks: list[Chunk] = []
        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            all_chunks.extend(
                chunk_text(
                    text,
                    source=source,
                    page=page_num,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
            )
        return all_chunks

    return []


def load_directory(
    directory: Path,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
    extensions: Iterable[str] = (".md", ".txt", ".pdf"),
) -> list[Chunk]:
    """Recursively load all supported documents from a directory."""
    ext_set = {e.lower() for e in extensions}
    chunks: list[Chunk] = []
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in ext_set:
            chunks.extend(load_file(path, chunk_size=chunk_size, chunk_overlap=chunk_overlap))
    return chunks
