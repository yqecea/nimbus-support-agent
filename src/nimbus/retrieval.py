"""Markdown corpus loading and two retrieval strategies.

The baseline index uses naive fixed-size chunks and raw BM25 over chunk text.
The improved index splits documents on markdown headings and indexes the
document title and section heading together with the body text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from rank_bm25 import BM25Okapi

from .config import CORPUS_DIR

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "do",
    "does",
    "for",
    "from",
    "how",
    "i",
    "if",
    "in",
    "is",
    "it",
    "its",
    "me",
    "my",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "was",
    "what",
    "when",
    "where",
    "which",
    "who",
    "will",
    "with",
    "you",
    "your",
    "about",
    "can",
    "we",
    "our",
    "they",
    "their",
}


def _stem(token: str) -> str:
    """Tiny suffix stripper so 'plans'/'plan' and 'included'/'include' match."""
    if len(token) > 4 and token.endswith("ies"):
        token = token[:-3] + "y"
    elif len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        token = token[:-1]
    if len(token) > 4 and token.endswith("ing"):
        token = token[:-3]
    elif len(token) > 4 and token.endswith("ed"):
        token = token[:-2]
    elif len(token) > 4 and token.endswith("e"):
        token = token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    section: str
    text: str

    def citation(self) -> str:
        return f"{self.doc_id} § {self.section}"


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


def load_documents(corpus_dir: Path | None = None) -> list[tuple[str, str]]:
    """Return (doc_id, raw markdown) sorted by doc_id."""
    root = corpus_dir or CORPUS_DIR
    docs = []
    for path in sorted(root.glob("*.md")):
        docs.append((path.stem, path.read_text(encoding="utf-8")))
    if not docs:
        raise ValueError(f"No markdown documents found in {root}")
    return docs


def _doc_title(doc_id: str, raw: str) -> str:
    for line in raw.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return doc_id.replace("-", " ").title()


def naive_chunks(docs: list[tuple[str, str]], size: int = 600, overlap: int = 100) -> list[Chunk]:
    """Fixed-size character chunks, ignoring document structure."""
    chunks: list[Chunk] = []
    step = size - overlap
    for doc_id, raw in docs:
        title = _doc_title(doc_id, raw)
        start = 0
        index = 0
        while start < len(raw):
            piece = raw[start : start + size].strip()
            if piece:
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc_id}#naive-{index}",
                        doc_id=doc_id,
                        doc_title=title,
                        section="chunk",
                        text=piece,
                    )
                )
            index += 1
            start += step
    return chunks


def section_chunks(docs: list[tuple[str, str]]) -> list[Chunk]:
    """Heading-aware chunks: one chunk per '##' section, including its heading."""
    chunks: list[Chunk] = []
    for doc_id, raw in docs:
        title = _doc_title(doc_id, raw)
        current_section = "Overview"
        buffer: list[str] = []

        def flush() -> None:
            body = "\n".join(buffer).strip()
            if body:
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc_id}#{current_section.lower().replace(' ', '-')}",
                        doc_id=doc_id,
                        doc_title=title,
                        section=current_section,
                        text=body,
                    )
                )

        for line in raw.splitlines():
            if line.startswith("# "):
                continue
            if line.startswith("## "):
                flush()
                current_section = line[3:].strip()
                buffer = []
            else:
                buffer.append(line)
        flush()
    return chunks


class BM25Index:
    """Small in-memory BM25 index over Chunk objects."""

    def __init__(self, chunks: list[Chunk], *, index_metadata: bool) -> None:
        self.chunks = chunks
        self.index_metadata = index_metadata
        corpus = [self._tokens(c) for c in chunks]
        self._bm25 = BM25Okapi(corpus)

    def _tokens(self, chunk: Chunk) -> list[str]:
        if self.index_metadata:
            text = f"{chunk.doc_title} {chunk.section} {chunk.section} {chunk.text}"
        else:
            text = chunk.text
        return tokenize(text)

    def search(self, query: str, top_k: int = 4) -> list[Hit]:
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(zip(self.chunks, scores), key=lambda pair: pair[1], reverse=True)
        return [Hit(chunk=c, score=float(s)) for c, s in ranked[:top_k] if s > 0]


class BaselineRetriever:
    """Naive fixed-size chunks, raw BM25, top-3."""

    def __init__(self, corpus_dir: Path | None = None, top_k: int = 3) -> None:
        self.top_k = top_k
        self.index = BM25Index(naive_chunks(load_documents(corpus_dir)), index_metadata=False)

    def search(self, query: str, top_k: int | None = None) -> list[Hit]:
        return self.index.search(query, top_k or self.top_k)


class ImprovedRetriever:
    """Heading-aware chunks, metadata-aware BM25, score threshold, top-4."""

    def __init__(
        self, corpus_dir: Path | None = None, top_k: int = 4, min_score: float = 1.0
    ) -> None:
        self.top_k = top_k
        self.min_score = min_score
        self.index = BM25Index(section_chunks(load_documents(corpus_dir)), index_metadata=True)

    def search(self, query: str, top_k: int | None = None) -> list[Hit]:
        hits = self.index.search(query, top_k or self.top_k)
        return [h for h in hits if h.score >= self.min_score]


def format_passages(hits: list[Hit]) -> str:
    if not hits:
        return "No relevant documents found."
    lines = []
    for i, hit in enumerate(hits, start=1):
        c = hit.chunk
        lines.append(
            f"PASSAGE {i} — doc_id={c.doc_id} | section={c.section} | score={hit.score:.2f}"
        )
        lines.append(c.text.strip())
        lines.append("")
    return "\n".join(lines).strip()
