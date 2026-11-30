"""Token-exact prefix and query-aware rendering of existing file summaries."""

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import PurePosixPath


_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z_0-9]*|[0-9]+")
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_HEADER = re.compile(r"^(class|(?:async )?def)\s+([\w.]+)\s*\(")
_DOC_BREAK = re.compile(r"\n+|(?<=[.!?])\s+")
_COMMON = frozenset("and are for from has have how in into is it of on or that the this to was when with self none".split())


def _terms(text):
    words = _IDENTIFIER.findall(text)
    full = {word.lower() for word in words}
    pieces = {part.lower() for word in words for piece in word.split("_")
              for part in _CAMEL_BOUNDARY.split(piece)}
    return full, {term for term in full | pieces if len(term) > 1 and term not in _COMMON}


@dataclass(frozen=True)
class InputConfig:
    truncation: str = "prefix"
    max_length: int = 512
    query_token_cap: int = 192
    path_tokens: int = 32
    global_tokens: int = 48
    signature_tokens: int = 180
    docstring_tokens: int = 56
    query_tail_fraction: float = 0.25

    def validate(self, special_tokens):
        if self.truncation not in ("prefix", "query_aware"):
            raise ValueError("Unknown truncation policy")
        if not 1 <= self.query_token_cap < self.max_length - special_tokens:
            raise ValueError("query_token_cap must leave room for file tokens and special tokens")
        if min(self.path_tokens, self.global_tokens, self.signature_tokens, self.docstring_tokens) <= 0:
            raise ValueError("File component budgets must be positive")
        if not 0 < self.query_tail_fraction < 1:
            raise ValueError("query_tail_fraction must be between 0 and 1")


@dataclass(frozen=True)
class Fragment:
    kind: str
    text: str
    symbol: str = ""


def _split_summary(summary):
    """AST-v1 is plain text, so declaration-looking docstring lines are ambiguous."""
    lines = summary.splitlines()
    path = lines[0].strip() if lines else ""
    if path.lower().endswith(".py"):
        lines = lines[1:]
    else:
        path = ""
    fragments = []
    owner = ""
    doc_kind = "module_docstring"
    for line in lines:
        line = line.strip()
        if header := _HEADER.match(line):
            kind, owner = header.groups()
            category = "class" if kind == "class" else "signature"
            fragments.append(Fragment(category, line, owner))
            doc_kind = "member_docstring"
        else:
            fragments.extend(Fragment(doc_kind, text.strip(), owner)
                             for text in _DOC_BREAK.split(line) if text.strip())
    return path, fragments


class PairInputEncoder:
    def __init__(self, tokenizer, config):
        self.tokenizer = tokenizer
        self.config = config
        self.special_tokens = tokenizer.num_special_tokens_to_add(pair=True)
        config.validate(self.special_tokens)
        self._query_features = lru_cache(maxsize=128)(self._make_query_features)

    def _tokens(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False, verbose=False)

    def _make_query_features(self, query):
        return self._tokens(query), _terms(query)

    def select(self, query, summary):
        config = self.config
        if config.truncation == "prefix":
            query_ids = self.tokenizer.encode(query, add_special_tokens=False, truncation=True,
                                              max_length=config.query_token_cap)
            budget = config.max_length - self.special_tokens - len(query_ids)
            file_ids = self.tokenizer.encode(summary, add_special_tokens=False, truncation=True,
                                             max_length=budget)
            return query_ids, file_ids

        full_query_ids, (query_symbols, query_terms) = self._query_features(query)
        cap = config.query_token_cap
        query_ids = full_query_ids[:cap]
        if len(full_query_ids) > cap and cap > 1:
            tail = min(cap - 1, max(1, round(cap * config.query_tail_fraction)))
            # Keep the original beginning and end, with a real separator if it fits.
            separator = self._tokens("\n...\n")[:max(0, cap - tail - 1)]
            query_ids = full_query_ids[:cap - tail - len(separator)] + separator + full_query_ids[-tail:]

        budget = config.max_length - self.special_tokens - len(query_ids)
        path, fragments = _split_summary(summary)
        file_ids = self._path_ids(path, budget)
        lower_query = query.lower()

        def relevance(fragment):
            _, words = _terms(fragment.text)
            leaf = fragment.symbol.rsplit(".", 1)[-1].lower()
            explicit = leaf in query_symbols and len(leaf) > 1 and leaf not in _COMMON
            qualified = "." in fragment.symbol and fragment.symbol.lower() in lower_query
            overlap = len(words & query_terms)
            return (qualified or explicit, qualified, overlap + overlap / max(1, len(words)))

        signatures = [part for part in fragments if part.kind in ("class", "signature")]
        docs = [part for part in fragments if part.kind not in ("class", "signature")]
        # Preserve a compact outline independently of lexical relevance.
        classes = [part for part in signatures if part.kind == "class"]
        outline_sources = classes or signatures
        if len(outline_sources) > 4:
            last = len(outline_sources) - 1
            outline_sources = [outline_sources[i * last // 3] for i in range(4)]
        outline = [Fragment("outline", ("class " if part.kind == "class" else "def ") + part.symbol)
                   for part in outline_sources]
        ranked_signatures = sorted(signatures, key=relevance, reverse=True)
        ranked_docs = sorted(docs, key=relevance, reverse=True)
        used = set()
        token_cache = {}

        def fill(parts, limit):
            remaining = min(limit, budget - len(file_ids))
            for part in parts:
                if remaining <= 0:
                    break
                if part.text in used:
                    continue
                if part not in token_cache:
                    token_cache[part] = self._tokens(("\n" if path or file_ids else "") + part.text)
                ids = token_cache[part]
                if len(ids) <= remaining:
                    file_ids.extend(ids)
                    remaining -= len(ids)
                    used.add(part.text)

        fill(outline, config.global_tokens)
        fill(ranked_signatures, config.signature_tokens)
        fill(ranked_docs, config.docstring_tokens)
        # Reuse all spare category and issue budget. Before extra prose, give
        # high-scoring declarations another chance to fit as complete lines.
        fill(ranked_signatures, budget)
        fill(ranked_docs, budget)
        if len(file_ids) < budget:
            doc = next((part for part in ranked_docs if part.text not in used), None)
            if doc is not None:
                file_ids.extend(self._tokens(("\n" if file_ids else "") + doc.text)[:budget - len(file_ids)])
        return query_ids, file_ids

    def _path_ids(self, path, budget):
        if not path:
            return []
        whole = self._tokens(path)
        if len(whole) <= min(budget, self.config.path_tokens):
            return whole
        filename = PurePosixPath(path).name
        filename_ids = self._tokens(filename)
        # The path budget is soft if the basename itself needs extra tokens.
        limit = min(budget, max(self.config.path_tokens, len(filename_ids)))
        if len(whole) <= limit:
            return whole
        # RoBERTa subword boundaries may depend on the directory prefix. Encode
        # the shortened path as text so the basename decodes exactly when it fits.
        components = path.split("/")
        shortened = filename_ids
        for count in range(2, len(components)):
            candidate = self._tokens(".../" + "/".join(components[-count:]))
            if len(candidate) > limit:
                break
            shortened = candidate
        return shortened[-limit:]

    def pair_ids(self, query, summary):
        query_ids, file_ids = self.select(query, summary)
        return self.tokenizer.build_inputs_with_special_tokens(query_ids, file_ids)


def signature_lines(text):
    return [line.strip() for line in text.splitlines()
            if (header := _HEADER.match(line.strip())) and header[1] != "class"]
