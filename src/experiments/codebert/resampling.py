"""Standard-library-only conversion of a prepared ZIP into matched experiments."""

import hashlib
import json
import platform
import tarfile
import tempfile
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

from .sampling import (
    POOL_UNIFORM_VERSION, STRATEGIES, prepared_context,
    resample_prepared_hard, validate_prepared_training_record,
)

REQUIRED = (
    "train/instances.jsonl", "train/manifest.json",
    "train/random.jsonl", "train/hard.jsonl", "train/mixed.jsonl",
    "dev/instances.jsonl", "dev/manifest.json",
)


def digest_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def archive_prefix(archive: ZipFile) -> str:
    candidates = [name[:-len("train/instances.jsonl")] for name in archive.namelist()
                  if name.endswith("train/instances.jsonl")]
    if len(candidates) != 1:
        raise ValueError("ZIP must contain exactly one prepared train/instances.jsonl")
    prefix = candidates[0]
    names = archive.namelist()
    if any(names.count(prefix + member) != 1 for member in REQUIRED):
        raise ValueError("ZIP has missing or duplicate required train/dev members")
    return prefix


def _arm_summary(details: list[dict]) -> dict:
    count = sum(item["selected_hard"] for item in details)
    return {
        "issues": len(details),
        "issues_where_selection_can_change": sum(item["selection_can_change"] for item in details),
        "issues_with_changed_hard_set": sum(item["changed"] for item in details),
        "selected_hard": count,
        "fallback_negatives": sum(item["fallback_count"] for item in details),
        "replaced_hard": sum(item["replaced_hard"] for item in details),
        "mean_old_hard_rank": sum(sum(item["old_hard_ranks"]) for item in details) / count if count else None,
        "mean_new_hard_rank": sum(sum(item["new_hard_ranks"]) for item in details) / count if count else None,
        "per_issue": details,
    }


def _build(archive_path: Path, output: Path, seed: int) -> dict:
    details = {arm: [] for arm in ("hard", "mixed")}
    source_hashes = {}
    train_ids = []
    source_counts = {arm: Counter() for arm in STRATEGIES}
    positives = 0
    with ZipFile(archive_path) as archive, ExitStack() as stack:
        prefix = archive_prefix(archive)
        manifest_raw = archive.read(prefix + "train/manifest.json")
        manifest = json.loads(manifest_raw)
        if manifest.get("split") != "train":
            raise ValueError("Source training manifest does not declare train")
        for relative in ("train", "baseline/train", "dev"):
            (output / relative).mkdir(parents=True)
        (output / "baseline/train/manifest.json").write_bytes(manifest_raw)
        source_hashes["train/manifest.json"] = hashlib.sha256(manifest_raw).hexdigest()
        inputs = {arm: stack.enter_context(archive.open(prefix + f"train/{arm}.jsonl"))
                  for arm in STRATEGIES}
        originals = {arm: stack.enter_context((output / f"baseline/train/{arm}.jsonl").open("wb"))
                     for arm in STRATEGIES}
        modified = {arm: stack.enter_context((output / f"train/{arm}.jsonl").open("wb"))
                    for arm in STRATEGIES}
        hashers = {member: hashlib.sha256() for member in (
            "train/instances.jsonl", *(f"train/{arm}.jsonl" for arm in STRATEGIES),
        )}
        seen = set()
        with archive.open(prefix + "train/instances.jsonl") as instances:
            for raw in instances:
                hashers["train/instances.jsonl"].update(raw)
                instance = json.loads(raw)
                iid = instance["instance_id"]
                if iid in seen:
                    raise ValueError(f"Duplicate training issue: {iid}")
                seen.add(iid)
                train_ids.append(iid)
                positives += len(instance["gold_files"])
                for arm in STRATEGIES:
                    line = inputs[arm].readline()
                    if not line:
                        raise ValueError(f"Missing {arm} training row for {iid}")
                    hashers[f"train/{arm}.jsonl"].update(line)
                    record = json.loads(line)
                    if record["strategy"] != arm or record["seed"] != manifest["seed"]:
                        raise ValueError("Source record strategy/seed differs from manifest")
                    validate_prepared_training_record(record, instance)
                    originals[arm].write(line)
                    source_counts[arm].update(pair["negative_source"] for pair in record["pairs"]
                                              if pair["label"] == 0)
                    if arm == "random":
                        modified[arm].write(line)
                    else:
                        new_record, detail = resample_prepared_hard(record, instance, seed=seed)
                        modified[arm].write((json.dumps(new_record, ensure_ascii=False) + "\n").encode())
                        details[arm].append(detail)
        if any(stream.read(1) for stream in inputs.values()):
            raise ValueError("Training arm contains extra rows after prepared instances")
        if not train_ids or manifest["retained"] != len(train_ids):
            raise ValueError("Training retained count differs from source rows")
        if manifest.get("selected_ids", train_ids) != train_ids:
            raise ValueError("Source selected issue order differs from training rows")
        if (manifest["positive_pairs_per_condition"] != positives
                or manifest["negative_pairs_per_condition"] != 3 * positives):
            raise ValueError("Source pair counts differ from training rows")
        for arm in STRATEGIES:
            if manifest["fallback_negatives"][arm] != source_counts[arm]["random_fallback"]:
                raise ValueError("Source fallback totals differ from pair tags")
        source_hashes.update({name: hasher.hexdigest() for name, hasher in hashers.items()})
        for stream in (*originals.values(), *modified.values()):
            stream.close()

        dev_manifest_raw = archive.read(prefix + "dev/manifest.json")
        dev_manifest = json.loads(dev_manifest_raw)
        if dev_manifest.get("split") != "dev":
            raise ValueError("Source development manifest does not declare dev")
        if dev_manifest.get("summary_policy", "ast-v1") != manifest.get("summary_policy", "ast-v1"):
            raise ValueError("Train/dev summary policies differ")
        (output / "dev/manifest.json").write_bytes(dev_manifest_raw)
        source_hashes["dev/manifest.json"] = hashlib.sha256(dev_manifest_raw).hexdigest()
        dev_hasher = hashlib.sha256()
        dev_ids = set()
        evaluated = 0
        baseline_totals = Counter()
        with archive.open(prefix + "dev/instances.jsonl") as dev, (output / "dev/instances.jsonl").open("wb") as saved:
            for line in dev:
                dev_hasher.update(line)
                saved.write(line)
                instance = json.loads(line)
                iid = instance["instance_id"]
                if iid in dev_ids or iid in seen:
                    raise ValueError("Duplicate dev issue or train/dev overlap")
                dev_ids.add(iid)
                _, gold, ranking = prepared_context(instance)
                if not gold:
                    continue
                evaluated += 1
                for k in (1, 5, 10, 30):
                    baseline_totals[f"recall_at_{k}"] += len(gold.intersection(ranking[:k])) / len(gold)
                baseline_totals["reciprocal_rank"] += next(
                    (1 / rank for rank, path in enumerate(ranking, start=1) if path in gold), 0,
                )
                baseline_totals["all_gold_at_5"] += gold <= set(ranking[:5])
        if not evaluated or dev_manifest["retained"] != len(dev_ids):
            raise ValueError("Dev is empty or its retained count differs from source rows")
        source_hashes["dev/instances.jsonl"] = dev_hasher.hexdigest()

    config = {
        "hard_selection": POOL_UNIFORM_VERSION, "resample_seed": seed,
        "per_epoch_resampling": False, "preserve_original_random": True,
        "preserve_original_fallback": True,
        "mixed_pool_excludes_preserved_random": True,
        "arm_hard_selection": {"random": "original", "hard": POOL_UNIFORM_VERSION,
                               "mixed": POOL_UNIFORM_VERSION},
    }
    archive_sha256 = digest_file(archive_path)
    write_json(output / "train/manifest.json", {
        **manifest, "sampling_config": config,
        "resampling_source": {"archive_sha256": archive_sha256,
                              "members_sha256": source_hashes},
    })
    report = {
        "version": POOL_UNIFORM_VERSION, "generator_python": platform.python_version(),
        "sampling_config": config, "source_archive_name": archive_path.name,
        "source_archive_sha256": archive_sha256, "source_members_sha256": source_hashes,
        "train": {"issues": len(train_ids), "positives_per_arm": positives,
                  "negatives_per_arm": 3 * positives,
                  "negative_source_counts": {arm: dict(counts) for arm, counts in source_counts.items()}},
        "dev": {"issues": len(dev_ids), "evaluated": evaluated,
                "excluded_no_eligible_gold": len(dev_ids) - evaluated,
                "bm25_metrics": {key: value / evaluated for key, value in baseline_totals.items()}},
        "arms": {arm: _arm_summary(rows) for arm, rows in details.items()},
        "checks": {"all_training_records_validated": True, "train_dev_disjoint": True,
                   "original_random_bytes_preserved": True, "original_dev_bytes_preserved": True,
                   "positives_and_nonhard_pairs_preserved": True,
                   "source_test_data_not_read": True},
    }
    report["output_sha256"] = {
        str(path.relative_to(output)): digest_file(path)
        for path in sorted(output.rglob("*")) if path.is_file()
    }
    write_json(output / "resampling_report.json", report)
    return report


def build_resampled_dataset(archive_path: Path, output: Path, *, seed: int = 42) -> dict:
    """Publish only a fully checked new output; never extract arbitrary ZIP paths."""
    archive_path, output = Path(archive_path), Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Use a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".codebert-resample-", dir=output.parent) as temporary:
        staging = Path(temporary) / "payload"
        staging.mkdir()
        report = _build(archive_path, staging, seed)
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Output appeared during generation: {output}")
        staging.rename(output)
    return report


def bundle_dataset(output: Path, bundle: Path) -> None:
    """Package both original/new train arms and shared dev; no Test or weights."""
    output, bundle = Path(output).resolve(), Path(bundle).absolute()
    if bundle.exists() or bundle.is_symlink():
        raise FileExistsError(f"Use a new archive path: {bundle}")
    if bundle.is_relative_to(output):
        raise ValueError("Bundle must be outside the dataset directory")
    bundle.parent.mkdir(parents=True, exist_ok=True)
    target = bundle.open("xb")
    try:
        with target, tarfile.open(fileobj=target, mode="w:gz") as archive:
            for path in sorted(output.rglob("*")):
                if path.is_file():
                    archive.add(path, arcname=str(path.relative_to(output)), recursive=False)
    except BaseException:
        bundle.unlink(missing_ok=True)
        raise
