"""Prepare a new resumable Train, full Dev, or independent Test corpus."""

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from experiments.codebert.corpus import build_split, sha256_file
from experiments.codebert.pilot import DATASET_ID, PILOT_DATASET_REVISION
from utility.swebench import REQUIRED_COLUMNS, SweBenchInstance, load_instances


def download_split(split, root):
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow as pa
    import pyarrow.parquet as pq

    directory = root / "raw" / PILOT_DATASET_REVISION
    output = directory / f"{split}.parquet"
    if output.exists():
        return directory
    options = {"repo_type": "dataset", "revision": PILOT_DATASET_REVISION}
    names = HfApi().list_repo_files(DATASET_ID, **options)
    shards = sorted(name for name in names
                    if name.startswith(f"data/{split}-") and name.endswith(".parquet"))
    if not shards:
        raise ValueError(f"No official {split} shards at {PILOT_DATASET_REVISION}")
    tables = [pq.read_table(hf_hub_download(DATASET_ID, name, **options,
                                          cache_dir=root / "hf_dataset"),
                            columns=list(REQUIRED_COLUMNS)) for name in shards]
    directory.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".parquet.tmp")
    pq.write_table(pa.concat_tables(tables), temporary)
    temporary.replace(output)
    return directory


def load_train_selection(selection_path, seed):
    import pyarrow.parquet as pq

    manifest = json.loads(selection_path.read_text(encoding="utf-8"))
    if manifest["seed"] != seed:
        raise ValueError("The requested seed differs from the fixed selection seed")
    train = manifest["splits"]["train"]
    filename = Path(train["parquet"])
    if filename.name != str(filename):
        raise ValueError("The selected Parquet must be next to selection.json")
    path = selection_path.parent / filename
    digest = sha256_file(path)
    if digest != train["parquet_sha256"]:
        raise ValueError("The selected Parquet differs from selection.json")
    rows = pq.read_table(path, columns=list(REQUIRED_COLUMNS)).to_pylist()
    if len(rows) != train["rows"] or [row["instance_id"] for row in rows] != train["instance_ids"]:
        raise ValueError("The selected rows differ from selection.json")
    if any(value is None for row in rows for value in row.values()):
        raise ValueError("The selected Parquet has missing required fields")
    source = {"sha256": digest, "selection_sha256": sha256_file(selection_path),
              "dataset": manifest["dataset"], "revision": manifest["revision"]}
    return [SweBenchInstance(**row) for row in rows], source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "dev", "test"), required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--data-dir", type=Path, help="Local split Parquets")
    inputs.add_argument("--download-data", action="store_true", help="Fetch the pinned official split")
    inputs.add_argument("--train-selection", type=Path, help="Fixed selection.json and its adjacent Parquet")
    parser.add_argument("--repo-dir", type=Path, help="Reuse an existing bare snapshot cache")
    parser.add_argument("--local-only", action="store_true", help="Use cached Git snapshots without fetching")
    parser.add_argument("--train-count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--max-new", type=int, help="Stop after at most this many new issues")
    parser.add_argument("--summary-policy", choices=("ast-v1", "structure-v2"), default="ast-v1")
    args = parser.parse_args()
    if args.retries < 0 or args.train_count < 1 or (args.max_new is not None and args.max_new < 1):
        parser.error("Counts must be positive and retries nonnegative")
    if args.train_selection and args.split != "train":
        parser.error("--train-selection requires --split train")
    if not shutil.which("git"):
        parser.error("Git is required on PATH")
    if args.train_selection:
        instances, source = load_train_selection(args.train_selection, args.seed)
    else:
        directory = download_split(args.split, args.output_root) if args.download_data else args.data_dir
        source = {"sha256": sha256_file(directory / f"{args.split}.parquet")}
        if args.download_data:
            source.update(dataset=DATASET_ID, revision=PILOT_DATASET_REVISION)
        instances = load_instances(args.split, directory)
    manifest = build_split(instances, args.output_root, split=args.split,
                           target=args.train_count, seed=args.seed, source=source,
                           retries=args.retries, fetch=not args.local_only,
                           summary_policy=args.summary_policy, max_new=args.max_new,
                           fixed_train=bool(args.train_selection), repo_dir=args.repo_dir)
    if manifest:
        print(f"Published {manifest['retained']} {args.split} issues")
        return 0
    print("No complete split published. Progress is in the split SQLite database.")
    return 0 if args.max_new is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
