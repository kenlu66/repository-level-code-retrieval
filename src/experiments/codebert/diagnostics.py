"""Input visibility and train-only learning-capacity diagnostics."""

import hashlib
import re
from collections import Counter
from pathlib import PurePosixPath

import torch
from torch.nn import functional as F

from .truncation import InputConfig, PairInputEncoder, signature_lines

HEADER_MARKER = re.compile(r"(?m)^(?:async def |def |class )")


def inspect_pair(tokenizer, query: str, summary: str, *, max_length=512, query_cap=192,
                 input_encoder=None) -> dict:
    """Reproduce model inputs exactly, with heuristic structure counts.

    These counts do not identify relevance or establish whether omitted text was
    needed. Docstrings may themselves contain lines that look like signatures.
    """
    query_ids = tokenizer.encode(query, add_special_tokens=False, verbose=False)
    summary_ids = tokenizer.encode(summary, add_special_tokens=False, verbose=False)
    encoder = input_encoder or PairInputEncoder(tokenizer, InputConfig(max_length=max_length,
                                                                      query_token_cap=query_cap))
    visible_query, visible_file = encoder.select(query, summary)
    pair_ids = tokenizer.build_inputs_with_special_tokens(visible_query, visible_file)
    file_text = tokenizer.decode(visible_file)
    source_path = summary.split("\n", 1)[0].strip()
    source_path = source_path if source_path.lower().endswith(".py") else ""
    visible_path = file_text.split("\n", 1)[0].strip()
    full_signatures = Counter(signature_lines(summary))
    kept_signatures = full_signatures & Counter(signature_lines(file_text))
    return {
        "truncation": encoder.config.truncation,
        "query_tokens": len(query_ids), "summary_tokens": len(summary_ids),
        "visible_query_tokens": len(visible_query), "visible_summary_tokens": len(visible_file),
        "untruncated_pair_tokens": len(query_ids) + len(summary_ids) + encoder.special_tokens,
        "pair_tokens": len(pair_ids), "query_truncated": len(query_ids) > len(visible_query),
        "summary_truncated": summary_ids != visible_file,
        "file_path": source_path or None,
        "full_path_retained": bool(source_path and source_path == visible_path),
        "filename_retained": bool(source_path and PurePosixPath(source_path).name
                                  == PurePosixPath(visible_path).name),
        "function_signatures_total": full_signatures.total(),
        "function_signatures_retained": kept_signatures.total(),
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
