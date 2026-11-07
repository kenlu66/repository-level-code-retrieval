"""Bounded real-data pilot: pinned subset selection and snapshot preprocessing.

Only experiment-2 files use these helpers. The teammate's baseline is unchanged.
"""

import hashlib
import json
import re
import subprocess
import time
import tokenize
from dataclasses import asdict
from io import BytesIO
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from experiments.bm25.bm25 import BM25Retriever
from experiments.bm25.run import build_document
from utility.evaluation import extract_modified_files
from utility.repository import get_repo_path, is_candidate
from utility.swebench import REQUIRED_COLUMNS, SweBenchInstance

from .run import PreparedInstance, prepared_record
from .summary import cached_summary

DATASET_ID = "princeton-nlp/SWE-bench"
PILOT_DATASET_REVISION = "e48e2bd1e9fecd5bbd641e9414ac59da9f2e69f6"
REPO_PATTERN = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
COMMIT_PATTERN = re.compile(r"[a-fA-F0-9]{40}")


def write_json(path: Path, value: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def select_subset(root: Path, train_count=10, dev_count=5, *, revision: str | None = None) -> dict:
    """Read first N official rows by HTTP range; do not request test data.

    Parquet readers may fetch full column chunks/row groups, so transferred bytes
    can exceed the retained subset. Only five required columns are retained.
    """
    from huggingface_hub import HfApi, HfFileSystem

    if train_count <= 0 or dev_count <= 0:
        raise ValueError("Subset counts must be positive")
    root.mkdir(parents=True, exist_ok=False)
    api = HfApi()
    revision = api.dataset_info(DATASET_ID, revision=revision).sha if revision else api.dataset_info(DATASET_ID).sha
    files = api.list_repo_files(DATASET_ID, repo_type="dataset", revision=revision)
    fs = HfFileSystem()
    manifest = {"dataset": DATASET_ID, "revision": revision,
                "selection": "first N rows in sorted original split shard order; no label filtering",
                "representative_benchmark": False, "splits": {}}
    for split, count in (("train", train_count), ("dev", dev_count)):
        shards = sorted(p for p in files if p.startswith(f"data/{split}-") and p.endswith(".parquet"))
        rows, used_shards = [], []
        started = time.perf_counter()
        for shard in shards:
            remote = f"datasets/{DATASET_ID}@{revision}/{shard}"
            with fs.open(remote, "rb", block_size=1024 * 1024) as file:
                reader = pq.ParquetFile(file)
                for batch in reader.iter_batches(batch_size=count, columns=list(REQUIRED_COLUMNS)):
                    rows.extend(batch.to_pylist()[:count - len(rows)])
                    if len(rows) == count:
                        break
            used_shards.append(shard)
            if len(rows) == count:
                break
        if len(rows) != count:
            raise ValueError(f"Requested {count} {split} rows, found {len(rows)}")
        raw = root / "raw" / f"{split}.parquet"
        raw.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), raw)
        manifest["splits"][split] = {
            "rows": len(rows), "row_indices": list(range(count)), "source_shards": used_shards,
            "instance_ids": [row["instance_id"] for row in rows],
            "repositories": sorted({row["repo"] for row in rows}),
            "parquet_sha256": hashlib.sha256(raw.read_bytes()).hexdigest(),
            "selection_seconds": time.perf_counter() - started,
        }
        write_json(root / "selection.json", manifest)
        print(json.dumps({"split": split, **manifest["splits"][split]}), flush=True)
    return manifest


def git_bytes(repo_path: Path, *arguments: str, input_bytes=None) -> bytes:
    result = subprocess.run(["git", f"--git-dir={repo_path}", *arguments],
                            input=input_bytes, capture_output=True, check=False)
    if result.returncode:
        raise RuntimeError(result.stderr.decode("utf-8", errors="replace").strip())
    return result.stdout


def ensure_snapshot(instance: SweBenchInstance, repo_dir: Path) -> dict:
    """Fetch one exact depth-1 snapshot, without checkout or full history.

    Blobs for the snapshot are fetched together to avoid one network fetch per
    source file. All writes are within experiment-2's dedicated pilot repo_dir.
    """
    if (not REPO_PATTERN.fullmatch(instance.repo)
            or any(p in (".", "..") for p in instance.repo.split("/"))
            or not COMMIT_PATTERN.fullmatch(instance.base_commit)):
        raise ValueError("Invalid repository or commit")
    repo_dir.mkdir(parents=True, exist_ok=True)
    target = get_repo_path(instance.repo, repo_dir)
    started = time.perf_counter()
    if not target.exists():
        subprocess.run(["git", "init", "--bare", str(target)], check=True, capture_output=True)
        git_bytes(target, "remote", "add", "origin", f"https://github.com/{instance.repo}.git")
    if git_bytes(target, "rev-parse", "--is-bare-repository").strip() != b"true":
        raise ValueError(f"Expected bare pilot repository: {target}")
    origin = git_bytes(target, "remote", "get-url", "origin").decode().strip()
    if origin != f"https://github.com/{instance.repo}.git":
        raise ValueError("Pilot repository origin does not match selected dataset repository")
    present = subprocess.run(["git", f"--git-dir={target}", "cat-file", "-e",
                              f"{instance.base_commit}^{{commit}}"], capture_output=True).returncode == 0
    if not present:
        print(f"Fetching one snapshot: {instance.repo}@{instance.base_commit}", flush=True)
        git_bytes(target, "fetch", "--depth=1", "--no-tags", "origin",
                  f"{instance.base_commit}:refs/pilot/{instance.base_commit}")
    else:
        # Keep snapshots reachable and advertise cached commits for subsequent
        # fetch negotiation, rather than redownloading independent full packs.
        git_bytes(target, "update-ref", f"refs/pilot/{instance.base_commit}", instance.base_commit)
    return {"repo": instance.repo, "base_commit": instance.base_commit,
            "status": "cached" if present else "fetched", "seconds": time.perf_counter() - started}


def read_sources_batch(repo_path: Path, commit: str) -> tuple[list[str], list[str], dict]:
    """One tree read and one cat-file process; match baseline's decoding exactly."""
    if not COMMIT_PATTERN.fullmatch(commit):
        raise ValueError("Expected full commit SHA")
    started = time.perf_counter()
    tree = git_bytes(repo_path, "ls-tree", "-r", "-z", commit)
    paths, objects = [], []
    for entry in tree.split(b"\0"):
        if not entry:
            continue
        header, raw_path = entry.split(b"\t", 1)
        path = raw_path.decode("utf-8", errors="surrogateescape")
        if not is_candidate(path):
            continue
        mode, kind, oid = header.split()
        if kind != b"blob":
            raise ValueError(f"Candidate is not a blob: {path}")
        paths.append(path)
        objects.append(oid)
    tree_seconds = time.perf_counter() - started
    started = time.perf_counter()
    payload = git_bytes(repo_path, "cat-file", "--batch", input_bytes=b"\n".join(objects) + b"\n") if objects else b""
    buffer = BytesIO(payload)
    sources, raw_bytes = [], 0
    for oid in objects:
        header = buffer.readline().rstrip(b"\n").split()
        if len(header) != 3 or header[:2] != [oid, b"blob"]:
            raise RuntimeError(f"Unexpected cat-file response: {header}")
        size = int(header[2])
        source = buffer.read(size)
        if len(source) != size or buffer.read(1) != b"\n":
            raise RuntimeError("Truncated cat-file blob")
        raw_bytes += size
        try:
            encoding, _ = tokenize.detect_encoding(BytesIO(source).readline)
            decoded = source.decode(encoding)
        except (LookupError, SyntaxError, UnicodeDecodeError):
            decoded = source.decode("utf-8", errors="replace")
        sources.append(decoded)
    return paths, sources, {"tree_seconds": tree_seconds,
                            "source_read_seconds": time.perf_counter() - started,
                            "source_bytes": raw_bytes, "candidate_count": len(paths)}


def prepare_profiled(instance: SweBenchInstance, root: Path) -> tuple[PreparedInstance, dict]:
    """Cache complete prepared records; timings distinguish fresh work from hits."""
    # Invalidate when any owning preprocessing implementation changes.
    src = Path(__file__).resolve().parents[2]
    owners = [Path(__file__), Path(__file__).with_name("summary.py"),
              src / "utility/repository.py", src / "utility/evaluation.py",
              src / "experiments/bm25/bm25.py", src / "experiments/bm25/run.py"]
    digest = hashlib.sha256(json.dumps(asdict(instance), sort_keys=True).encode())
    for path in owners:
        digest.update(path.read_bytes())
    cache = root / "prepared_cache" / f"{digest.hexdigest()}.json"
    started = time.perf_counter()
    if cache.is_file():
        value = json.loads(cache.read_text(encoding="utf-8"))
        from experiments.bm25.bm25 import RankedFile
        from .summary import FileSummary
        record = value["instance"]
        result = PreparedInstance(
            instance_id=record["instance_id"], repo=record["repo"], base_commit=record["base_commit"],
            query=record["query"], summaries=tuple(FileSummary(**s) for s in record["summaries"]),
            gold_files=tuple(record["gold_files"]), bm25_ranking=tuple(RankedFile(**r) for r in record["bm25_ranking"]),
        )
        return result, {"cache_hit": True, "total_seconds": time.perf_counter() - started,
                        "original_timings": value["timings"]}
    repo_path = get_repo_path(instance.repo, root / "repos")
    paths, sources, timings = read_sources_batch(repo_path, instance.base_commit)
    phase = time.perf_counter()
    ranking = BM25Retriever(paths, [build_document(p, s) for p, s in zip(paths, sources, strict=True)]).search(
        instance.problem_statement, top_k=30)
    timings["bm25_seconds"] = time.perf_counter() - phase
    phase = time.perf_counter()
    summaries = tuple(cached_summary(instance.repo, instance.base_commit, p, s, root / "summaries")
                      for p, s in zip(paths, sources, strict=True))
    timings["summary_seconds"] = time.perf_counter() - phase
    gold = tuple(sorted(extract_modified_files(instance.patch).intersection(paths)))
    result = PreparedInstance(instance.instance_id, instance.repo, instance.base_commit,
                              instance.problem_statement, summaries, gold, tuple(ranking))
    timings.update(cache_hit=False, total_seconds=time.perf_counter() - started,
                   summary_fallback_count=sum(s.parse_status != "ok" for s in summaries))
    write_json(cache, {"instance": prepared_record(result), "timings": timings})
    return result, timings
