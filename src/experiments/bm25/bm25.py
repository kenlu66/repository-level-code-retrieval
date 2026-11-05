"""Tokenize documents, build a BM25 index, and rank candidate files."""

import re
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

TOKEN_PATTERN = re.compile(r"[A-Za-z_][A-Za-z_0-9]*|[0-9]+")


def tokenize(text: str) -> list[str]:
    """Normalize issue or source text into tokens for BM25.

    The baseline lowercases text, preserves complete Python-style identifiers,
    and retains standalone numbers. More elaborate identifier splitting can be
    evaluated later as a separate preprocessing choice.

    Args:
        text: Issue text or a file's textual representation.

    Returns:
        Tokens in their original order, normalized to lowercase.
    """
    return TOKEN_PATTERN.findall(text.lower())


@dataclass(frozen=True)
class RankedFile:
    """One file returned by BM25 in rank order."""

    path: str
    score: float
    rank: int


class BM25Retriever:
    """Rank a fixed set of candidate files with BM25 Okapi."""

    def __init__(
        self,
        paths: list[str],
        documents: list[str],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        """Build an in-memory BM25 index.

        Args:
            paths: Repository-relative path for each candidate document.
            documents: Textual representation corresponding to each path.
            k1: Term-frequency saturation parameter; must be positive.
            b: Document-length normalization parameter in the range [0, 1].

        Raises:
            ValueError: If inputs are empty, inconsistent, or parameters are
                outside their supported ranges.
        """
        if not paths:
            raise ValueError("BM25 corpus must contain at least one file")
        if len(paths) != len(documents):
            raise ValueError(
                "paths and documents must have the same length: "
                f"got {len(paths)} paths and {len(documents)} documents"
            )
        if len(set(paths)) != len(paths):
            raise ValueError("candidate paths must be unique")
        if k1 <= 0:
            raise ValueError("k1 must be positive")
        if not 0 <= b <= 1:
            raise ValueError("b must be between 0 and 1")

        tokenized_documents = [tokenize(document) for document in documents]
        if not any(tokenized_documents):
            raise ValueError("BM25 corpus must contain at least one token")

        self._paths = tuple(paths)
        self._index = BM25Okapi(tokenized_documents, k1=k1, b=b)

    def search(self, query: str, top_k: int = 30) -> list[RankedFile]:
        """Return the highest-scoring files for a query.

        Files with equal scores are ordered lexicographically by path so the
        same inputs always produce the same ranking.

        Args:
            query: Issue text used as the retrieval query.
            top_k: Maximum number of ranked files to return.

        Returns:
            Up to ``top_k`` files in descending score order with one-based
            ranks.

        Raises:
            ValueError: If ``top_k`` is not positive.
        """
        if top_k <= 0:
            raise ValueError("top_k must be positive")

        scores = self._index.get_scores(tokenize(query))
        ordered_indices = sorted(
            range(len(self._paths)),
            key=lambda index: (-float(scores[index]), self._paths[index]),
        )
        return [
            RankedFile(
                path=self._paths[index],
                score=float(scores[index]),
                rank=rank,
            )
            for rank, index in enumerate(ordered_indices[:top_k], start=1)
        ]
