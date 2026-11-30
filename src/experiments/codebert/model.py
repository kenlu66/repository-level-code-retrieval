"""Joint issue/file CodeBERT encoder with a one-logit relevance head."""

import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import AutoModel, AutoTokenizer

from .summary import FileSummary
from .truncation import InputConfig, PairInputEncoder

MODEL_ID = "microsoft/codebert-base"
MODEL_REVISION = "3b0952feddeffad0063f274080e3c23d75e7eb39"


class CodeBERTCrossEncoder(nn.Module):
    """Fine-tune the entire encoder and a dropout + linear CLS scoring head.

    Deterministic prefix truncation reserves up to 192 issue tokens, then gives
    the remaining 512-token budget (including pair separators) to the summary.
    Short issues leave more space for code. Files start with their path.
    """

    def __init__(self, encoder, tokenizer, *, max_length=512, query_token_cap=192,
                 dropout=0.1, input_config=None):
        super().__init__()
        config = input_config or InputConfig(max_length=max_length, query_token_cap=query_token_cap)
        # RoBERTa positions start above padding_idx, e.g. 514 positions allow 512 tokens.
        position_limit = encoder.config.max_position_embeddings - tokenizer.pad_token_id - 1
        if config.max_length > min(512, position_limit):
            raise ValueError("max_length exceeds CodeBERT's supported input limit")
        self.encoder = encoder
        self.tokenizer = tokenizer
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(encoder.config.hidden_size, 1)
        self.input_encoder = PairInputEncoder(tokenizer, config)
        self.max_length = config.max_length
        self.query_token_cap = config.query_token_cap
        self.model_id = MODEL_ID
        self.revision = MODEL_REVISION

    @classmethod
    def from_pretrained(cls, *, cache_dir: Path, local_files_only=True, **kwargs):
        options = dict(revision=MODEL_REVISION, cache_dir=str(cache_dir),
                       local_files_only=local_files_only, trust_remote_code=False)
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, **options)
        encoder = AutoModel.from_pretrained(MODEL_ID, **options)
        return cls(encoder, tokenizer, **kwargs)

    def encode_pairs(self, queries: Sequence[str], summaries: Sequence[str]) -> dict[str, torch.Tensor]:
        if not queries or len(queries) != len(summaries):
            raise ValueError("A nonempty batch needs one summary per query")
        ids = [self.input_encoder.pair_ids(query, summary)
               for query, summary in zip(queries, summaries, strict=True)]
        batch = self.tokenizer.pad({"input_ids": ids}, padding=True,
                                   return_attention_mask=True, return_tensors="pt")
        device = next(self.parameters()).device
        return {key: value.to(device) for key, value in batch.items()}

    def forward(self, **inputs):
        hidden = self.encoder(**inputs).last_hidden_state[:, 0]
        return self.head(self.dropout(hidden)).squeeze(-1)

    def input_settings(self):
        return {**asdict(self.input_encoder.config), "special_tokens": self.input_encoder.special_tokens}

    def save_checkpoint(self, path: Path, *, metadata: dict | None = None):
        """Self-contained inference checkpoint, without optimizer/resume state."""
        path.mkdir(parents=True, exist_ok=True)
        self.encoder.save_pretrained(path / "encoder", safe_serialization=True)
        self.tokenizer.save_pretrained(path / "tokenizer")
        save_file({k: v.detach().cpu().contiguous() for k, v in self.head.state_dict().items()},
                  str(path / "head.safetensors"))
        config = {
            "model_id": self.model_id, "revision": self.revision,
            "max_length": self.max_length, "query_token_cap": self.query_token_cap,
            "input_encoding": self.input_settings(),
            "dropout": self.dropout.p, "metadata": metadata or {},
        }
        (path / "reranker.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load_checkpoint(cls, path: Path):
        config = json.loads((path / "reranker.json").read_text(encoding="utf-8"))
        encoder = AutoModel.from_pretrained(path / "encoder", local_files_only=True,
                                             trust_remote_code=False)
        tokenizer = AutoTokenizer.from_pretrained(path / "tokenizer", local_files_only=True,
                                                  trust_remote_code=False)
        settings = dict(config.get("input_encoding", {}))
        special = settings.pop("special_tokens", None)
        input_config = InputConfig(**settings) if settings else None
        model = cls(encoder, tokenizer, max_length=config["max_length"],
                    query_token_cap=config["query_token_cap"], dropout=config["dropout"],
                    input_config=input_config)
        if special is not None and special != model.input_encoder.special_tokens:
            raise ValueError("Checkpoint tokenizer's special token count differs from saved configuration")
        model.head.load_state_dict(load_file(str(path / "head.safetensors")))
        model.model_id, model.revision = config["model_id"], config["revision"]
        return model


class NeuralScorer:
    """Adapter for rerank_record: issue/summaries only, no labels or patches."""

    def __init__(self, model: CodeBERTCrossEncoder, batch_size=4):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.model, self.batch_size = model, batch_size

    @torch.inference_mode()
    def __call__(self, query: str, summaries: Sequence[FileSummary]) -> list[float]:
        self.model.eval()
        scores = []
        for start in range(0, len(summaries), self.batch_size):
            texts = [item.text for item in summaries[start:start + self.batch_size]]
            batch = self.model.encode_pairs([query] * len(texts), texts)
            scores.extend(self.model(**batch).float().cpu().tolist())
        return scores
