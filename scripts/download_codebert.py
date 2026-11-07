"""Fetch only the pinned official PyTorch CodeBERT checkpoint and tokenizer."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from huggingface_hub import snapshot_download
from experiments.codebert.model import MODEL_ID, MODEL_REVISION


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "data/cache/codebert/huggingface")
    args = parser.parse_args()
    path = snapshot_download(
        MODEL_ID, revision=MODEL_REVISION, cache_dir=str(args.cache_dir),
        allow_patterns=["config.json", "pytorch_model.bin", "vocab.json", "merges.txt",
                        "tokenizer_config.json", "special_tokens_map.json"],
    )
    print(f"Pinned CodeBERT snapshot: {path}")


if __name__ == "__main__":
    main()
