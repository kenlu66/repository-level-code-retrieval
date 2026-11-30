"""Select reproducible train/dev subsets from local SWE-bench Parquet files."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import pyarrow.parquet as parquet

ROOT = Path(__file__).resolve().parents[1]


def file_digest(path: Path) -> str:
    """Compute a streaming SHA-256 digest."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sample_splits(
    data_dir: Path,
    output_dir: Path,
    train_count: int = 1000,
    dev_count: int = 100,
    seed: int = 42,
) -> dict:
    """Sample each official split independently without replacement.

    Keep selected rows in source order and retain every Parquet column. Counts
    refer to candidate issues, before downstream preprocessing exclusions.
    Refuse existing outputs; never read test data or filter by model results.
    """
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    subsets = {}
    selection = {
        "seed": seed,
        "method": "uniform_without_replacement",
        "order": "source_row_order",
        "splits": {},
    }
    source_manifest = data_dir / "manifest.json"
    if source_manifest.is_file():
        selection["source_manifest"] = json.loads(source_manifest.read_text())
    for split, count in (("train", train_count), ("dev", dev_count)):
        if count <= 0:
            raise ValueError(f"{split} count must be positive")
        path = data_dir / f"{split}.parquet"
        table = parquet.read_table(path)
        if count > table.num_rows:
            raise ValueError(f"{split}: requested {count}, available {table.num_rows}")
        ids = table.column("instance_id").to_pylist()
        if any(not isinstance(item, str) or not item for item in ids):
            raise ValueError(f"{split}: instance IDs must be nonempty strings")
        if len(ids) != len(set(ids)):
            raise ValueError(f"{split}: duplicate instance IDs")
        indices = sorted(random.Random(seed).sample(range(table.num_rows), count))
        subsets[split] = table.take(indices)
        selection["splits"][split] = {
            "source_path": str(path.resolve()),
            "source_sha256": file_digest(path),
            "source_rows": table.num_rows,
            "rows": count,
            "row_indices": indices,
            "instance_ids": [ids[index] for index in indices],
        }
    if set(selection["splits"]["train"]["instance_ids"]).intersection(
        selection["splits"]["dev"]["instance_ids"]
    ):
        raise ValueError("Selected train/dev instance IDs overlap")

    output_dir.mkdir(parents=True, exist_ok=False)
    for split, subset in subsets.items():
        path = output_dir / f"{split}.parquet"
        parquet.write_table(subset, path)
        selection["splits"][split]["parquet_sha256"] = file_digest(path)
    (output_dir / "selection.json").write_text(
        json.dumps(selection, indent=2) + "\n", encoding="utf-8"
    )
    return selection


def main() -> None:
    """Write the sampled Parquets and provenance manifest to a new directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/raw/swebench")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-count", type=int, default=1000)
    parser.add_argument("--dev-count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = sample_splits(
        args.data_dir, args.output_dir, args.train_count, args.dev_count, args.seed
    )
    for split, metadata in result["splits"].items():
        print(f"{split}: {metadata['rows']} candidate issues")
    print(f"Saved to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
