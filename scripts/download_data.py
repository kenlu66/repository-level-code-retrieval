import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw" / "swebench"
CACHE_DIR = DATA_DIR / "cache" / "huggingface"
REPO_DIR = DATA_DIR / "repos"
PROCESSED_DIR = DATA_DIR / "processed"

# The Princeton release contains the train/dev/test splits used in our proposal.
# The newer SWE-bench/SWE-bench release currently exposes only dev and test.
DATASET_NAME = "princeton-nlp/SWE-bench"
AVAILABLE_SPLITS = ("train", "dev", "test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download SWE-bench metadata into data/raw/swebench."
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=AVAILABLE_SPLITS,
        default=list(AVAILABLE_SPLITS),
        help="Dataset splits to download (default: train dev test).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace Parquet files that already exist.",
    )
    return parser.parse_args()


def load_manifest() -> dict:
    manifest_path = RAW_DIR / "manifest.json"
    if not manifest_path.exists():
        return {"dataset": DATASET_NAME, "splits": {}}
    with manifest_path.open(encoding="utf-8") as file:
        return json.load(file)


def save_manifest(manifest: dict) -> None:
    manifest_path = RAW_DIR / "manifest.json"
    temporary_path = manifest_path.with_suffix(".json.tmp")
    temporary_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(manifest_path)


def download_split(split: str, force: bool, manifest: dict) -> None:
    output_path = RAW_DIR / f"{split}.parquet"
    if output_path.exists() and not force:
        print(f"Skipping existing split: {output_path}")
        return

    print(f"Downloading {DATASET_NAME} split={split} ...")
    dataset = load_dataset(
        DATASET_NAME,
        split=split,
        cache_dir=str(CACHE_DIR),
    )

    temporary_path = output_path.with_suffix(".parquet.tmp")
    dataset.to_parquet(str(temporary_path))
    temporary_path.replace(output_path)

    manifest["splits"][split] = {
        "columns": dataset.column_names,
        "file": output_path.name,
        "rows": len(dataset),
        "size_bytes": output_path.stat().st_size,
    }
    print(f"Saved {len(dataset):,} instances to {output_path}")


def main() -> None:
    args = parse_args()
    for directory in (RAW_DIR, CACHE_DIR, REPO_DIR, PROCESSED_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest()
    for split in args.splits:
        download_split(split, args.force, manifest)

    manifest["dataset"] = DATASET_NAME
    manifest["updated_at"] = datetime.now(UTC).isoformat()
    save_manifest(manifest)
    print(f"Manifest written to {RAW_DIR / 'manifest.json'}")


if __name__ == "__main__":
    main()
