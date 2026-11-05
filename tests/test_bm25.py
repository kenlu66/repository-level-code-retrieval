import pytest

from experiments.bm25.bm25 import BM25Retriever, RankedFile, tokenize


def test_tokenize_normalizes_words_identifiers_and_numbers() -> None:
    """Tokenization should be simple, deterministic, and code-aware."""
    assert tokenize("HTTPError in parse_value2: 404!") == [
        "httperror",
        "in",
        "parse_value2",
        "404",
    ]


def test_search_ranks_the_most_relevant_document_first() -> None:
    """A document matching a distinctive query term should rank first."""
    retriever = BM25Retriever(
        paths=["src/parser.py", "src/database.py", "src/utils.py"],
        documents=[
            "parser indentation syntax error",
            "database connection timeout",
            "parser utility functions",
        ],
    )

    ranking = retriever.search("parser indentation error")

    assert ranking[0].path == "src/parser.py"
    assert ranking[0].rank == 1
    assert ranking[0].score > ranking[1].score


def test_search_applies_top_k_and_one_based_ranks() -> None:
    """The result count should be bounded and ranks should start at one."""
    retriever = BM25Retriever(
        paths=["c.py", "a.py", "b.py"],
        documents=["charlie", "alpha", "bravo"],
    )

    ranking = retriever.search("alpha", top_k=2)

    assert len(ranking) == 2
    assert [result.rank for result in ranking] == [1, 2]


def test_search_breaks_equal_scores_by_path() -> None:
    """Lexicographic tie-breaking should make rankings reproducible."""
    retriever = BM25Retriever(
        paths=["z.py", "a.py", "m.py"],
        documents=["zero", "alpha", "middle"],
    )

    ranking = retriever.search("unmatched query")

    assert [result.path for result in ranking] == ["a.py", "m.py", "z.py"]
    assert all(result.score == 0.0 for result in ranking)


def test_search_is_repeatable() -> None:
    """Identical inputs should return identical immutable result values."""
    retriever = BM25Retriever(
        paths=["a.py", "b.py"],
        documents=["parser error", "database error"],
    )

    first = retriever.search("parser", top_k=1)
    second = retriever.search("parser", top_k=1)

    assert first == second
    assert isinstance(first[0], RankedFile)


def test_retriever_rejects_mismatched_inputs() -> None:
    """Every candidate path must have one corresponding document."""
    with pytest.raises(ValueError, match="same length"):
        BM25Retriever(paths=["a.py"], documents=[])


def test_retriever_rejects_empty_or_tokenless_corpus() -> None:
    """BM25 requires at least one candidate containing an indexable token."""
    with pytest.raises(ValueError, match="at least one file"):
        BM25Retriever(paths=[], documents=[])
    with pytest.raises(ValueError, match="at least one token"):
        BM25Retriever(paths=["empty.py"], documents=["!!!"])


def test_search_rejects_nonpositive_top_k() -> None:
    """A requested result count must be positive."""
    retriever = BM25Retriever(paths=["a.py"], documents=["alpha"])

    with pytest.raises(ValueError, match="top_k"):
        retriever.search("alpha", top_k=0)
