"""Retrieval logic: similarity scores, filtering, and building the context passed to the LLM.

Everything here is pure Python/NumPy so it can be unit-tested without models.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence, TypeVar

import numpy as np

T = TypeVar("T")


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity of two vectors; 0.0 if either has zero length."""
    va, vb = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    return float(va @ vb / denom) if denom > 0 else 0.0


def cosine_similarity_matrix(query: Sequence[float], matrix: np.ndarray) -> np.ndarray:
    """Cosine similarity between one query vector and each row of ``matrix``."""
    q = np.asarray(query, dtype=float)
    m = np.asarray(matrix, dtype=float)
    norms = np.linalg.norm(m, axis=1) * np.linalg.norm(q)
    with np.errstate(divide="ignore", invalid="ignore"):
        sims = np.where(norms > 0, m @ q / np.where(norms > 0, norms, 1.0), 0.0)
    return sims


def min_max_normalize(scores: Sequence[float]) -> list[float]:
    """Rescale scores to [0, 1]. If all scores are equal, every score becomes 1.0."""
    if len(scores) == 0:
        return []
    lo, hi = min(scores), max(scores)
    if hi == lo:
        return [1.0 for _ in scores]
    return [(s - lo) / (hi - lo) for s in scores]


def filter_top_k(
    items: Sequence[T], scores: Sequence[float], k: int = 3, threshold: float = 0.7
) -> list[tuple[T, float]]:
    """Min-max normalise ``scores``, keep items at or above ``threshold``, return the best ``k``.

    The normalisation is relative to the candidates, so the best match always scores 1.0 and the
    threshold removes chunks that are much worse than the best one.
    """
    if len(items) != len(scores):
        raise ValueError("items and scores must have the same length")
    normalized = min_max_normalize(list(scores))
    kept = [(item, s) for item, s in zip(items, normalized) if s >= threshold]
    kept.sort(key=lambda pair: pair[1], reverse=True)
    return kept[:k]


def source_info(metadata: Mapping[str, Any], include_page: bool = False) -> str:
    """Human-readable source line for a retrieved document."""
    info = (
        f"Source ID: {metadata.get('id', 'N/A')}, Type: {metadata.get('type', 'N/A')}, "
        f"Source: {metadata.get('source', 'Unknown')}"
    )
    if include_page:
        info += f", Page Number: {metadata.get('page_number', 'N/A')}"
    return info


def text_context(metadata: Mapping[str, Any]) -> str:
    """Context block for a text document (original text, not the summary)."""
    return f"[text]{metadata['original_content']}\n{source_info(metadata)}\n"


def image_context(description: str, metadata: Mapping[str, Any]) -> str:
    """Context block for an image document, using its textual description or caption."""
    return f"[image]{description}\n{source_info(metadata, include_page=True)}\n"


def join_contexts(contexts: Sequence[str]) -> str:
    """Join context blocks with blank lines."""
    return "\n\n".join(contexts)


@dataclass
class ContextBuilder:
    """Collects context blocks until a token budget is used up.

    ``max_tokens`` is the model context window and ``completion_tokens`` is reserved for the
    answer, so at most ``max_tokens - completion_tokens`` tokens of context are accepted.
    ``count_tokens`` is any callable mapping a string to a token count (for example a GPT-2
    tokenizer); the default counts whitespace-separated words.
    """

    max_tokens: int = 8192
    completion_tokens: int = 1024
    count_tokens: Callable[[str], int] = field(default=lambda s: len(s.split()))
    contexts: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    used_tokens: int = 0

    @property
    def budget(self) -> int:
        return self.max_tokens - self.completion_tokens

    def add(self, context: str, source: str) -> bool:
        """Add a block if it fits in the remaining budget. Returns whether it was added."""
        needed = self.count_tokens(context)
        if self.used_tokens + needed > self.budget:
            return False
        self.contexts.append(context)
        self.sources.append(source)
        self.used_tokens += needed
        return True

    def combined(self) -> str:
        return join_contexts(self.contexts)
