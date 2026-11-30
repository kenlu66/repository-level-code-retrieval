"""Build and publish a reproducible SWE-bench corpus one issue at a time."""

import hashlib
import json
import random
import sqlite3
import subprocess
import time
from contextlib import ExitStack, closing
from dataclasses import asdict
from pathlib import Path

from experiments.bm25.bm25 import BM25Retriever
from experiments.bm25.run import build_document
from utility.evaluation import extract_modified_files
from utility.repository import get_repo_path

from .pilot import ensure_snapshot, read_sources_batch, write_json
from .run import PreparedInstance, prepared_record, training_record
from .sampling import STRATEGIES, sample_negatives
from .summary import summarize_file


def sha256_file(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def prepare_issue(issue, split, seed, repo_dir, *, fetch, summary_policy):
    if fetch:
        ensure_snapshot(issue, repo_dir)
    paths, sources, _ = read_sources_batch(get_repo_path(issue.repo, repo_dir), issue.base_commit)
    gold = sorted(extract_modified_files(issue.patch).intersection(paths))
    if split == "train":
        if not gold:
            return "excluded_no_eligible_gold", None
        if len(paths) < 4 * len(gold):
            return "excluded_insufficient_negatives", None
    ranking = BM25Retriever(paths, [build_document(p, s) for p, s in zip(paths, sources, strict=True)]
                            ).search(issue.problem_statement) if paths else []
    needed = set(gold).union(item.path for item in ranking)
    samples = {}
    if split == "train":
        for strategy in STRATEGIES:
            sample = samples[strategy] = sample_negatives(
                issue.instance_id, paths, gold, [r.path for r in ranking], strategy, seed=seed,
            )
            needed.update(item.path for item in sample.negatives)
    summaries = tuple(summarize_file(path, source, policy=summary_policy)
                      for path, source in zip(paths, sources, strict=True) if path in needed)
    result = PreparedInstance(issue.instance_id, issue.repo, issue.base_commit,
                              issue.problem_statement, summaries, tuple(gold), tuple(ranking),
                              candidate_count=len(paths))
    payload = {"instance": prepared_record(result), "candidate_count": len(paths)}
    if split == "train":
        payload["arms"] = {strategy: training_record(result, strategy, seed=seed, sample=sample)
                           for strategy, sample in samples.items()}
        payload["raw"] = asdict(issue)
    return "retained", payload


def process_issue(issue, config, repo_dir, prepare, pause):
    errors = []
    for attempt in range(config["retries"] + 1):
        try:
            status, payload = prepare(issue, config["split"], config["seed"], repo_dir,
                                      fetch=config["fetch"], summary_policy=config["summary_policy"])
            return status, payload, errors
        except (OSError, RuntimeError, subprocess.SubprocessError, ValueError, RecursionError) as error:
            errors.append(f"{type(error).__name__}: {error}")
            if attempt < config["retries"]:
                pause(min(2 ** attempt, 30))
    return "failed", None, errors


def publish(connection, root, config, issues):
    output = root / config["split"]
    output.mkdir(exist_ok=True)
    names = ["instances"]
    if config["split"] == "train":
        names.extend((*STRATEGIES, "selected_issues"))
    manifest = dict(config, retained=0, failed=0, excluded_no_eligible_gold=0,
                    excluded_insufficient_negatives=0, issues=[], selected_ids=[],
                    positive_pairs_per_condition=0, negative_pairs_per_condition=0,
                    fallback_negatives=dict.fromkeys(STRATEGIES, 0))
    with ExitStack() as stack:
        files = {name: stack.enter_context((output / f"{name}.jsonl.tmp").open("w", encoding="utf-8"))
                 for name in names}
        for position, status, raw_payload, raw_errors in connection.execute(
            "SELECT position, status, payload, errors FROM issues ORDER BY position"
        ):
            issue = issues[position]
            detail = {"position": position, "instance_id": issue.instance_id,
                      "repo": issue.repo, "base_commit": issue.base_commit, "status": status,
                      "errors": json.loads(raw_errors)}
            manifest["issues"].append(detail)
            manifest[status] += 1
            if status != "retained":
                continue
            payload = json.loads(raw_payload)
            manifest["selected_ids"].append(issue.instance_id)
            detail.update(candidate_count=payload["candidate_count"],
                          eligible_gold=len(payload["instance"]["gold_files"]))
            files["instances"].write(json.dumps(payload["instance"]) + "\n")
            if "arms" in payload:
                files["selected_issues"].write(json.dumps(payload["raw"]) + "\n")
                manifest["positive_pairs_per_condition"] += detail["eligible_gold"]
                manifest["negative_pairs_per_condition"] += 3 * detail["eligible_gold"]
                for strategy, record in payload["arms"].items():
                    files[strategy].write(json.dumps(record) + "\n")
                    manifest["fallback_negatives"][strategy] += record["fallback_count"]
    for name in names:
        (output / f"{name}.jsonl.tmp").replace(output / f"{name}.jsonl")
    write_json(output / "manifest.json", manifest)
    return manifest


def build_split(issues, root, *, split, target, seed, source, retries, fetch,
                summary_policy, max_new=None, fixed_train=False, repo_dir=None,
                prepare=prepare_issue, pause=time.sleep):
    """Resume the same plan. A bounded run never changes the selection order."""
    issues = list(issues)
    if not issues or len({issue.instance_id for issue in issues}) != len(issues):
        raise ValueError("Expected a nonempty split with unique issue IDs")
    if fixed_train and split != "train":
        raise ValueError("Fixed training selection requires the train split")
    if split == "train" and not fixed_train:
        issues.sort(key=lambda issue: issue.instance_id)
        random.Random(seed).shuffle(issues)
    else:
        target = len(issues)
    if not 0 < target <= len(issues):
        raise ValueError("Target exceeds available split rows")
    order = [issue.instance_id for issue in issues]
    config = {"format": 1, "split": split, "seed": seed, "target": target,
              "source": source, "available": len(issues), "retries": retries,
              "fetch": fetch, "summary_policy": summary_policy,
              "order_sha256": hashlib.sha256(json.dumps(order).encode()).hexdigest()}
    if fixed_train:
        config["fixed_train_selection"] = True
    if repo_dir is not None:
        config["repo_dir"] = str(repo_dir.resolve())
    snapshots = repo_dir if repo_dir is not None else root / "repos"
    root.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(root / f"{split}.sqlite3", timeout=1)) as db:
        db.execute("PRAGMA locking_mode=EXCLUSIVE")
        db.execute("BEGIN EXCLUSIVE")
        db.execute("CREATE TABLE IF NOT EXISTS config (value TEXT NOT NULL)")
        db.execute("""CREATE TABLE IF NOT EXISTS issues (
            position INTEGER PRIMARY KEY, status TEXT NOT NULL, payload TEXT, errors TEXT NOT NULL
        )""")
        saved = db.execute("SELECT value FROM config").fetchone()
        if saved and json.loads(saved[0]) != config:
            raise ValueError("Existing selection has different inputs or settings; use a new output root")
        plan = root / f"{split}_plan.json"
        if not saved:
            if plan.exists() or (root / split).exists():
                raise FileExistsError(f"Existing artifacts in {root}; use a new output root")
            db.execute("INSERT INTO config VALUES (?)", (json.dumps(config),))
        db.commit()
        if not plan.exists():
            write_json(plan, {**config, "ordered_ids": order})
        published = root / split / "manifest.json"
        if published.exists():
            return json.loads(published.read_text(encoding="utf-8"))
        count, retained = db.execute("SELECT COUNT(*), COALESCE(SUM(status='retained'), 0) FROM issues").fetchone()
        pending = []
        if split != "train":
            pending.extend(position for position, in db.execute(
                "SELECT position FROM issues WHERE status='failed' ORDER BY position"
            ))
        pending.extend(range(count, len(issues)))
        for position in pending[:max_new]:
            if retained == target:
                break
            issue = issues[position]
            status, payload, errors = process_issue(issue, config, snapshots, prepare, pause)
            with db:
                db.execute("INSERT OR REPLACE INTO issues VALUES (?, ?, ?, ?)",
                           (position, status, json.dumps(payload), json.dumps(errors)))
            print(f"{split} {position + 1}: {issue.instance_id}: {status}"
                  + (f" ({errors[-1]})" if errors else ""), flush=True)
            retained += status == "retained"
            count += 1
        if retained == target or (fixed_train and count == len(issues) and retained > 0):
            return publish(db, root, config, issues)
        return None
