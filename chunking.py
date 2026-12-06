"""Markdown loading, cleaning, and chunking for KnowledgeLens.

Pipeline for one file:
  1. Split the Markdown into sections at its headings (a section keeps its heading path).
  2. Remove fenced code blocks, turn table rows into sentences, and strip Markdown emphasis.
  3. Cut each section's words into overlapping windows of `size` words, `overlap` words shared.
  4. Give every non-empty window an identifier, its source path, and its heading path.
Chunks never cross a section boundary, so each citation points at one section of one file.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
FENCE_RE = re.compile(r"^\s*(```|~~~)")
TABLE_SEPARATOR_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")
LIST_MARKER_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'`])")


@dataclass(frozen=True)
class ChunkConfig:
    size: int = 120      # words per chunk
    overlap: int = 20    # words shared by neighbouring chunks

    def __post_init__(self) -> None:
        if self.size < 1:
            raise ValueError("chunk size must be at least 1 word")
        if not 0 <= self.overlap < self.size:
            raise ValueError("overlap must be at least 0 and smaller than the chunk size")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str   # unique, e.g. "lab04/README.md#003"
    source: str     # path relative to the guides folder, always with "/"
    heading: str    # heading path, e.g. "Lab 4 — Index Structures > 2. Concurrent B+ tree"
    text: str       # the words that are indexed and cited (no heading, no code)


def _clean_line(line: str) -> str:
    line = LINK_RE.sub(r"\1", line)
    line = re.sub(r"`([^`]*)`", r"\1", line)
    line = re.sub(r"(\*\*|__)(.+?)\1", r"\2", line)
    line = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\1", line)
    line = LIST_MARKER_RE.sub("", line)
    return line.strip()


def _table_row_to_sentence(line: str) -> str:
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    cells = [_clean_line(c) for c in cells if c]
    return "; ".join(cells) + "." if cells else ""


def parse_sections(markdown: str) -> list[tuple[str, str]]:
    """Return [(heading_path, body_text)] with code blocks removed and tables flattened."""
    heading_stack: list[str] = []      # heading titles by level
    sections: list[tuple[str, list[str]]] = []
    current: list[str] = []
    in_code = False

    def heading_path() -> str:
        return " > ".join(t for t in heading_stack if t)

    def flush() -> None:
        if current:
            sections.append((heading_path(), list(current)))
            current.clear()

    for raw in markdown.splitlines():
        if FENCE_RE.match(raw):
            in_code = not in_code
            continue
        if in_code:
            continue
        match = HEADING_RE.match(raw)
        if match:
            flush()
            level = len(match.group(1))
            title = _clean_line(match.group(2))
            del heading_stack[level - 1:]
            while len(heading_stack) < level - 1:
                heading_stack.append("")
            heading_stack.append(title)
            continue
        if not raw.strip():
            current.append("")          # paragraph break
            continue
        if TABLE_SEPARATOR_RE.match(raw):
            continue
        if raw.lstrip().startswith("|"):
            current.append(_table_row_to_sentence(raw))
        else:
            current.append(_clean_line(raw))
    flush()

    result = []
    for path, lines in sections:
        paragraphs = []
        buffer: list[str] = []
        for line in lines + [""]:
            if line.strip():
                buffer.append(line)
            elif buffer:
                paragraphs.append(" ".join(buffer))
                buffer = []
        body = " ".join(p for p in paragraphs if p.strip())
        body = re.sub(r"\s+", " ", body).strip()
        if body:
            result.append((path, body))
    return result


def window_words(words: list[str], size: int, overlap: int) -> list[str]:
    """Cut words into windows of `size` words; neighbours share `overlap` words."""
    step = size - overlap
    windows = []
    for start in range(0, len(words), step):
        piece = words[start:start + size]
        if piece:
            windows.append(" ".join(piece))
        if start + size >= len(words):
            break
    return windows


def chunk_markdown(markdown: str, source: str, config: ChunkConfig) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path, body in parse_sections(markdown):
        for piece in window_words(body.split(), config.size, config.overlap):
            if not piece.strip():
                continue                # never index an empty chunk
            index = len(chunks)
            chunks.append(Chunk(chunk_id=f"{source}#{index:03d}", source=source,
                                heading=path, text=piece))
    return chunks


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in SENTENCE_SPLIT_RE.split(text) if p.strip()]
    return parts


def load_corpus(root: Path, config: ChunkConfig) -> list[Chunk]:
    """Chunk every Markdown file under `root`, in a stable order."""
    root = Path(root)
    files = sorted(p for p in root.rglob("*.md") if not any(part.startswith(".") for part in p.parts))
    if not files:
        raise FileNotFoundError(f"no .md files under {root}; run fetch_guides.py first")
    chunks: list[Chunk] = []
    for path in files:
        source = path.relative_to(root).as_posix()
        chunks.extend(chunk_markdown(path.read_text(encoding="utf-8"), source, config))
    return chunks
