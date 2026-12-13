"""A small, dependency-free retrieval-augmented generation foundation.

Version 1 intentionally uses TF-IDF retrieval and extractive answers. That
keeps the full pipeline runnable and testable without an API key, while the
chunking, citation, abstention, and evaluation pieces carry over when an
embedding model and LLM are added later.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for",
    "from", "how", "i", "in", "is", "it", "me", "my", "of", "on", "or",
    "should", "the", "to", "what", "when", "where", "who", "with",
}


def tokenize(text: str) -> list[str]:
    """Return lowercase content tokens, removing common stop words."""
    return [
        token
        for token in TOKEN_PATTERN.findall(text.lower())
        if token not in STOP_WORDS
    ]


@dataclass(frozen=True)
class Chunk:
    source: str
    chunk_id: int
    text: str

    @property
    def citation(self) -> str:
        return f"[{self.source}#{self.chunk_id}]"


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float


def chunk_text(source: str, text: str, max_words: int = 90, overlap: int = 20) -> list[Chunk]:
    """Split text into overlapping word windows."""
    if max_words <= 0:
        raise ValueError("max_words must be positive")
    if overlap < 0 or overlap >= max_words:
        raise ValueError("overlap must be at least 0 and smaller than max_words")

    words = text.split()
    if not words:
        return []

    step = max_words - overlap
    chunks: list[Chunk] = []
    for start in range(0, len(words), step):
        window = words[start : start + max_words]
        if not window:
            break
        chunks.append(Chunk(source=source, chunk_id=len(chunks), text=" ".join(window)))
        if start + max_words >= len(words):
            break
    return chunks


def load_documents(folder: str | Path) -> list[Chunk]:
    """Load .txt and .md files from a folder and split them into chunks."""
    root = Path(folder)
    if not root.exists():
        raise FileNotFoundError(f"Document folder does not exist: {root}")

    chunks: list[Chunk] = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".txt", ".md"}:
            text = path.read_text(encoding="utf-8")
            chunks.extend(chunk_text(path.name, text))
    return chunks


class TfidfIndex:
    """A tiny TF-IDF index with cosine-similarity search."""

    def __init__(self, chunks: list[Chunk]) -> None:
        if not chunks:
            raise ValueError("At least one chunk is required")
        self.chunks = chunks
        self._vectors: list[dict[str, float]] = []
        self._idf: dict[str, float] = {}
        self._build()

    def _build(self) -> None:
        document_frequency: Counter[str] = Counter()
        term_counts: list[Counter[str]] = []

        for chunk in self.chunks:
            counts = Counter(tokenize(chunk.text))
            term_counts.append(counts)
            document_frequency.update(counts.keys())

        total = len(self.chunks)
        self._idf = {
            term: math.log((1 + total) / (1 + frequency)) + 1.0
            for term, frequency in document_frequency.items()
        }

        for counts in term_counts:
            vector = {
                term: (1.0 + math.log(count)) * self._idf[term]
                for term, count in counts.items()
            }
            self._vectors.append(self._normalize(vector))

    @staticmethod
    def _normalize(vector: dict[str, float]) -> dict[str, float]:
        norm = math.sqrt(sum(value * value for value in vector.values()))
        if norm == 0:
            return {}
        return {term: value / norm for term, value in vector.items()}

    def search(self, query: str, top_k: int = 3) -> list[SearchResult]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")

        query_counts = Counter(tokenize(query))
        query_vector = self._normalize(
            {
                term: (1.0 + math.log(count)) * self._idf.get(term, 0.0)
                for term, count in query_counts.items()
                if term in self._idf
            }
        )
        if not query_vector:
            return []

        results: list[SearchResult] = []
        for chunk, vector in zip(self.chunks, self._vectors, strict=True):
            score = sum(
                weight * vector.get(term, 0.0)
                for term, weight in query_vector.items()
            )
            if score > 0:
                results.append(SearchResult(chunk=chunk, score=score))

        return sorted(results, key=lambda result: result.score, reverse=True)[:top_k]


@dataclass(frozen=True)
class Answer:
    text: str
    citations: list[str]
    results: list[SearchResult]
    abstained: bool


def answer_question(
    index: TfidfIndex,
    question: str,
    top_k: int = 3,
    min_score: float = 0.08,
) -> Answer:
    """Return cited source passages, or abstain when retrieval is too weak."""
    results = index.search(question, top_k=top_k)
    strong_results = [result for result in results if result.score >= min_score]

    if not strong_results:
        return Answer(
            text="I do not have enough information in the provided documents to answer that.",
            citations=[],
            results=results,
            abstained=True,
        )

    passages = [
        f"{result.chunk.text} {result.chunk.citation}"
        for result in strong_results
    ]
    return Answer(
        text="\n\n".join(passages),
        citations=[result.chunk.citation for result in strong_results],
        results=strong_results,
        abstained=False,
    )


def evaluate_recall_at_k(index: TfidfIndex, eval_file: str | Path, top_k: int = 3) -> dict:
    """Measure whether the expected source appears in the top-k results.

    Each JSONL row needs ``question`` and ``expected_source``.
    """
    rows = [
        json.loads(line)
        for line in Path(eval_file).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError("Evaluation file is empty")

    hits = 0
    details: list[dict] = []
    for row in rows:
        results = index.search(row["question"], top_k=top_k)
        sources = [result.chunk.source for result in results]
        hit = row["expected_source"] in sources
        hits += int(hit)
        details.append(
            {
                "question": row["question"],
                "expected_source": row["expected_source"],
                "retrieved_sources": sources,
                "hit": hit,
            }
        )

    return {
        "questions": len(rows),
        "top_k": top_k,
        "recall_at_k": hits / len(rows),
        "details": details,
    }
