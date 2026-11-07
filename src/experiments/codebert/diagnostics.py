"""Input visibility and train-only learning-capacity diagnostics."""

import hashlib
import re

import torch
from torch.nn import functional as F

HEADER_MARKER = re.compile(r"(?m)^(?:async def |def |class )")


def inspect_pair(tokenizer, query: str, summary: str, *, max_length=512, query_cap=192) -> dict:
    """Reproduce prefix policy exactly; marker counts are textual heuristics.

    These counts do not identify relevance or establish whether omitted text was
    needed. Docstrings may themselves contain lines that look like signatures.
    """
    query_ids = tokenizer.encode(query, add_special_tokens=False, verbose=False)
    summary_ids = tokenizer.encode(summary, add_special_tokens=False, verbose=False)
    visible_query = query_ids[:query_cap]
    budget = max_length - tokenizer.num_special_tokens_to_add(pair=True) - len(visible_query)
    if budget <= 0:
        raise ValueError("Input policy leaves no summary budget")
    visible_file = summary_ids[:budget]
    pair_ids = tokenizer.build_inputs_with_special_tokens(visible_query, visible_file)
    file_text = tokenizer.decode(visible_file)
    return {
        "query_tokens": len(query_ids), "summary_tokens": len(summary_ids),
        "visible_query_tokens": len(visible_query), "visible_summary_tokens": len(visible_file),
        "pair_tokens": len(pair_ids), "query_truncated": len(query_ids) > len(visible_query),
        "summary_truncated": len(summary_ids) > len(visible_file),
        "header_markers_total": len(HEADER_MARKER.findall(summary)),
        "header_markers_visible": len(HEADER_MARKER.findall(file_text)),
        "encoded_sha256": hashlib.sha256(
            b"".join(int(i).to_bytes(4, "little") for i in pair_ids)).hexdigest(),
        "visible_query": tokenizer.decode(visible_query), "visible_summary": file_text,
    }


def classification_stats(logits: torch.Tensor, labels: torch.Tensor) -> dict:
    """Include margin and both classes: 75% all-negative accuracy is insufficient."""
    logits, labels = logits.detach().float().cpu(), labels.detach().float().cpu()
    if logits.ndim != 1 or labels.shape != logits.shape or not len(logits):
        raise ValueError("Expected equally sized nonempty one-dimensional logits/labels")
    if not torch.isfinite(logits).all() or not ((labels == 0) | (labels == 1)).all():
        raise ValueError("Expected finite logits and binary labels")
    positive, negative = logits[labels == 1], logits[labels == 0]
    if not len(positive) or not len(negative):
        raise ValueError("Capacity diagnostic needs both classes")
    return {
        "loss": F.binary_cross_entropy_with_logits(logits, labels).item(),
        "accuracy": ((logits >= 0) == labels.bool()).float().mean().item(),
        "margin": (positive.min() - negative.max()).item(),
        "positive_mean_probability": positive.sigmoid().mean().item(),
        "negative_mean_probability": negative.sigmoid().mean().item(),
        "logits": logits.tolist(),
    }


def capacity_passed(stats: dict, initial_loss: float) -> bool:
    """Predeclared diagnostic gate, evaluated only on the repeatedly trained set."""
    return stats["accuracy"] == 1.0 and stats["margin"] >= 0.5 and stats["loss"] <= initial_loss * 0.5
