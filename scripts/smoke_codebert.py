"""Offline synthetic plumbing check. No CodeBERT weights, learning, or benchmark claims."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pyarrow as pa
import pyarrow.parquet as pq

from experiments.bm25.run import run_instance
from experiments.codebert.run import prepare_instance, rerank_record, training_record
from experiments.codebert.sampling import STRATEGIES
from utility.swebench import load_instances


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True,
    ).stdout.strip()


def patch_for(paths: list[str]) -> str:
    return "".join(
        f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n"
        "@@ -1 +1 @@\n-old\n+new\n" for path in paths
    )


def make_fixture(root: Path) -> tuple[Path, Path]:
    """Make real Parquet files and a real local bare Git snapshot, without network."""
    source = root / "source"
    source.mkdir()
    git(source, "init")
    git(source, "config", "user.name", "Smoke Test")
    git(source, "config", "user.email", "smoke@example.invalid")
    (source / "src").mkdir()
    for i in range(36):
        (source / "src" / f"file{i:02d}.py").write_text(
            f'"""Example module {i}."""\nclass Example{i}:\n'
            '    def process(self, value: str) -> str:\n'
            '        """Process input."""\n        return value\n', encoding="utf-8",
        )
    (source / "src/legacy.py").write_text('print "Python 2 syntax"\n', encoding="utf-8")
    (source / "tests").mkdir()
    (source / "tests/test_example.py").write_text("assert True\n", encoding="utf-8")
    git(source, "add", ".")
    git(source, "commit", "-m", "Synthetic pre-fix snapshot")
    commit = git(source, "rev-parse", "HEAD")
    repos = root / "repos"
    repos.mkdir()
    git(root, "clone", "--bare", str(source), str(repos / "smoke__repo.git"))
    raw = root / "raw"
    raw.mkdir()
    for split in ("train", "dev"):
        rows = [
            {"instance_id": f"smoke-{split}-{name}", "repo": "smoke/repo", "base_commit": commit,
             "problem_statement": "unmatched_query_token", "patch": patch_for(paths)}
            for name, paths in (
                ("multi", ["src/file00.py", "src/file35.py"]),
                ("miss", ["src/file35.py"]),
                ("excluded", ["tests/test_example.py"]),
            )
        ]
        pq.write_table(pa.Table.from_pylist(rows), raw / f"{split}.parquet")
    return raw, repos


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def run_smoke(root: Path) -> dict:
    raw, repos = make_fixture(root)
    cache = root / "cache"
    train = prepare_instance(load_instances("train", raw, limit=1)[0], repos, cache_dir=cache)
    training_counts = {}
    for strategy in STRATEGIES:
        record = training_record(train, strategy)
        positives = [p for p in record["pairs"] if p["label"] == 1]
        negatives = [p for p in record["pairs"] if p["label"] == 0]
        check(len(negatives) == 3 * len(positives) == 6, "Wrong negative budget")
        check(not set(p["path"] for p in negatives).intersection(train.gold_files), "Gold sampled as negative")
        check(record == training_record(train, strategy), "Sampling is not repeatable")
        check("patch" not in record, "Patch leaked into model inputs")
        training_counts[strategy] = {"positive_pairs": len(positives), "negative_pairs": len(negatives)}
    # This scorer reverses BM25 by position ONLY; it does not read gold. Its
    # outputs exercise the inference contract, not neural localization quality.
    def simulated_scorer(query, summaries):
        return list(range(len(summaries)))

    records = []
    for instance in load_instances("dev", raw):
        prepared = prepare_instance(instance, repos, cache_dir=cache)
        baseline = run_instance(instance, repos)
        check(prepared.bm25_ranking == baseline.ranking, "Baseline candidate mismatch")
        record = rerank_record(prepared, simulated_scorer, scorer_name="SIMULATED_reverse_order_NOT_CodeBERT")
        check(set(p["path"] for p in record["ranking"]) == set(p.path for p in baseline.ranking), "Candidates changed")
        if baseline.metrics:
            check(record["baseline_metrics"] == baseline.metrics.to_dict(), "Baseline metric mismatch")
            check(record["metrics"]["recall_at_30"] == baseline.metrics.recall_at_30, "Recall@30 changed")
        if instance.instance_id.endswith("miss"):
            check(record["metrics"]["recall_at_30"] == 0, "Missed gold removed from evaluation")
        if instance.instance_id.endswith("excluded"):
            check(record["metrics"] is None, "No-gold exclusion failed")
        records.append(record)
    check(len(list(cache.glob("*.json"))) == 37, "Cache failed to reuse shared snapshot summaries")
    return {
        "status": "passed", "kind": "synthetic_plumbing_only", "model_trained": False,
        "eligible_files": len(train.summaries), "top_k": len(train.bm25_ranking),
        "cached_summaries": len(list(cache.glob("*.json"))),
        "training_counts": training_counts, "evaluation_records": records,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional JSON smoke evidence; not benchmark results.")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="codebert-smoke-") as temp:
        report = run_smoke(Path(temp))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "evaluation_records"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
