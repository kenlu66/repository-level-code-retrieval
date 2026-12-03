"""Auditable epoch-specific pool-uniform negatives; no model or network access."""

import hashlib
import json
import shutil
import platform
import tempfile
from contextlib import ExitStack
from pathlib import Path

from .resampling import digest_file, write_json
from .sampling import resample_prepared_hard, validate_prepared_training_record

DYNAMIC_VERSION = "dynamic_pool_uniform_v1"
SCHEDULE_FORMAT = "codebert_epoch_schedule_v1"


def epoch_seed(seed: int, epoch: int) -> int:
    """Use a local RNG seed, independent of model initialization and shuffling."""
    identity = f"{DYNAMIC_VERSION}:{seed}:{epoch}"
    return int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8], "big")


def epoch_config(seed, epoch):
    return {"hard_selection": DYNAMIC_VERSION, "resample_seed": seed,
            "epoch": epoch, "epoch_seed": epoch_seed(seed, epoch),
            "per_epoch_resampling": True,
            "preserve_original_random": True, "preserve_original_fallback": True}


def fixed_fingerprint(records) -> str:
    """Hash issue order, inputs and every positive/random/fallback pair."""
    digest = hashlib.sha256()
    for record in records:
        fixed = {key: record[key] for key in ("instance_id", "repo", "base_commit", "query", "strategy", "seed")}
        fixed["pairs"] = [pair for pair in record["pairs"] if pair["negative_source"] != "hard"]
        digest.update((json.dumps(fixed, sort_keys=True, ensure_ascii=False) + "\n").encode())
    return digest.hexdigest()


def read_records(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def safe_member(root, relative):
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Dataset members must be relative paths inside the dataset")
    path = Path(root) / relative
    if not path.resolve().is_relative_to(Path(root).resolve()):
        raise ValueError("Dataset member resolves outside the dataset")
    return path


def prepare_dynamic_dataset(static_root, train_instances, output, *, epochs=5, seed=42,
                            strategies=("hard", "mixed")):
    """Copy the static control and precompute subsequent epochs in a new dataset.

    Epoch one is copied byte-for-byte. Subsequent epochs independently redraw
    only hard-tagged slots from the same BM25 pool. Cross-epoch repetitions are
    allowed. Existing random/fallback slots and the static dataset stay intact.
    """
    static_root, train_instances, output = map(Path, (static_root, train_instances, output))
    strategies = tuple(strategies)
    if epochs < 1 or not strategies or len(set(strategies)) != len(strategies):
        raise ValueError("Epoch count must be positive and strategies must be unique")
    if not set(strategies) <= {"hard", "mixed"}:
        raise ValueError("Only hard and mixed support pool refresh; Random remains a static control")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Use a new output directory: {output}")
    if output.resolve().is_relative_to(static_root.resolve()):
        raise ValueError("Dynamic output must be outside the static dataset")
    audit_path = static_root / "resampling_report.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit["sampling_config"]["hard_selection"] != "pool_uniform_v1":
        raise ValueError("The source must be a static pool_uniform_v1 dataset")
    if audit["sampling_config"]["resample_seed"] != seed:
        raise ValueError("Seed must match the static first-epoch sampling seed")
    if digest_file(train_instances) != audit["source_members_sha256"]["train/instances.jsonl"]:
        raise ValueError("Prepared training snapshots differ from the static source")
    for member, expected in audit["output_sha256"].items():
        if digest_file(safe_member(static_root, member)) != expected:
            raise ValueError(f"Static dataset changed: {member}")
    manifest = json.loads((static_root / "train/manifest.json").read_text(encoding="utf-8"))
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".dynamic-pool-", dir=output.parent) as temporary:
        staging = Path(temporary) / "dataset"
        staging.mkdir()
        for member in (*audit["output_sha256"], "resampling_report.json"):
            destination = safe_member(staging, member)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(safe_member(static_root, member), destination)
        schedule = {
            "format": SCHEDULE_FORMAT, "sampler_version": DYNAMIC_VERSION,
            "generator_python": platform.python_version(),
            "epochs": epochs, "resample_seed": seed, "first_epoch": "static_pool_uniform_v1",
            "preserve_original_random": True, "preserve_original_fallback": True,
            "static_report_sha256": digest_file(audit_path),
            "train_instances_sha256": digest_file(train_instances),
            "dev_instances_sha256": audit["output_sha256"]["dev/instances.jsonl"],
            "strategies": {arm: [] for arm in strategies},
        }
        details = {arm: {str(epoch): [] for epoch in range(2, epochs + 1)} for arm in strategies}
        records_for_fingerprint = {arm: [] for arm in strategies}
        issue_ids = []
        with ExitStack() as stack:
            inputs = {arm: stack.enter_context((static_root / f"train/{arm}.jsonl").open(encoding="utf-8")) for arm in strategies}
            outputs = {}
            for epoch in range(2, epochs + 1):
                directory = staging / f"epochs/epoch_{epoch:03}"
                directory.mkdir(parents=True)
                config = epoch_config(seed, epoch)
                write_json(directory / "manifest.json", {**manifest, "sampling_config": config})
                for arm in strategies:
                    outputs[epoch, arm] = stack.enter_context((directory / f"{arm}.jsonl").open("w", encoding="utf-8"))
            with train_instances.open(encoding="utf-8") as snapshots:
                for line in snapshots:
                    instance = json.loads(line)
                    issue_ids.append(instance["instance_id"])
                    for arm in strategies:
                        raw = inputs[arm].readline()
                        if not raw:
                            raise ValueError("A static arm is missing training records")
                        base = json.loads(raw)
                        validate_prepared_training_record(base, instance)
                        if base["strategy"] != arm or base["seed"] != manifest["seed"]:
                            raise ValueError("Static strategy/seed differs from its manifest")
                        records_for_fingerprint[arm].append(base)
                        previous = {pair["path"] for pair in base["pairs"] if pair["negative_source"] == "hard"}
                        seen = set(previous)
                        for epoch in range(2, epochs + 1):
                            changed, detail = resample_prepared_hard(base, instance, seed=epoch_seed(seed, epoch))
                            changed["sampling_config"] = epoch_config(seed, epoch)
                            new = set(detail["new_hard_paths"])
                            seen.update(new)
                            detail.update({
                                "epoch": epoch, "changed_from_previous": previous != new,
                                "new_since_previous": len(new - previous),
                                "unique_hard_so_far": len(seen),
                            })
                            details[arm][str(epoch)].append(detail)
                            outputs[epoch, arm].write(json.dumps(changed, ensure_ascii=False) + "\n")
                            previous = new
            if any(stream.read(1) for stream in inputs.values()):
                raise ValueError("A static arm has extra records")
        if len(issue_ids) != manifest["retained"] or issue_ids != manifest["selected_ids"]:
            raise ValueError("Training issue order differs from the static manifest")
        for arm in strategies:
            fixed = fixed_fingerprint(records_for_fingerprint[arm])
            for epoch in range(1, epochs + 1):
                relative = f"train/{arm}.jsonl" if epoch == 1 else f"epochs/epoch_{epoch:03}/{arm}.jsonl"
                path = staging / relative
                rows = records_for_fingerprint[arm] if epoch == 1 else read_records(path)
                if fixed_fingerprint(rows) != fixed:
                    raise ValueError("Positive, random or fallback pairs changed between epochs")
                positives = sum(pair["label"] == 1 for row in rows for pair in row["pairs"])
                negatives = sum(pair["label"] == 0 for row in rows for pair in row["pairs"])
                if (positives, negatives) != (manifest["positive_pairs_per_condition"], manifest["negative_pairs_per_condition"]):
                    raise ValueError("Per-epoch training budget changed")
                entries = details[arm].get(str(epoch), [])
                schedule["strategies"][arm].append({
                    "epoch": epoch, "path": relative, "sha256": digest_file(path),
                    "manifest_sha256": digest_file(path.with_name("manifest.json")),
                    "fixed_pairs_sha256": fixed, "issues": len(issue_ids),
                    "positive_pairs": positives, "negative_pairs": negatives,
                    "changed_issues_from_previous": sum(d["changed_from_previous"] for d in entries),
                    "unique_hard_occurrences_so_far": sum(d["unique_hard_so_far"] for d in entries)
                    if entries else sum(row["selected_hard"] for row in rows),
                })
        write_json(staging / "epoch_schedule.json", schedule)
        write_json(staging / "dynamic_sampling_report.json", {
            "sampler_version": DYNAMIC_VERSION, "schedule": schedule,
            "per_issue_changes": details,
            "checks": {"first_epoch_static_bytes_preserved": True,
                       "fixed_pairs_preserved": True, "fixed_issue_order": True,
                       "per_epoch_budget_preserved": True, "test_data_not_read": True},
        })
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        staging.rename(output)
    return schedule


class EpochPairSchedule:
    """Verify a portable prepared schedule before allocating the model on a GPU."""

    def __init__(self, path, strategy, epochs, *, first_pairs, dev_instances):
        self.path = Path(path)
        self.root = self.path.parent
        self.schedule = json.loads(self.path.read_text(encoding="utf-8"))
        if self.schedule.get("format") != SCHEDULE_FORMAT or self.schedule.get("sampler_version") != DYNAMIC_VERSION:
            raise ValueError("Unsupported epoch schedule format")
        if epochs is None or not 1 <= epochs <= self.schedule["epochs"]:
            raise ValueError("Dynamic sampling requires --epochs within the prepared schedule")
        if digest_file(dev_instances) != self.schedule["dev_instances_sha256"]:
            raise ValueError("Dynamic schedule and Dev data differ")
        self.entries = self.schedule["strategies"].get(strategy)
        if not self.entries or len(self.entries) != self.schedule["epochs"]:
            raise ValueError("Missing or incomplete strategy schedule")
        if [entry["epoch"] for entry in self.entries] != list(range(1, len(self.entries) + 1)):
            raise ValueError("Schedule epochs must be contiguous and one-based")
        if digest_file(first_pairs) != self.entries[0]["sha256"]:
            raise ValueError("First training file differs from the static first epoch")
        self.strategy = strategy
        self.epochs = epochs
        self.fixed = self.entries[0]["fixed_pairs_sha256"]
        self.issue_ids = None
        for entry in self.entries[:epochs]:
            member = safe_member(self.root, entry["path"])
            if (digest_file(member) != entry["sha256"]
                    or digest_file(member.with_name("manifest.json")) != entry["manifest_sha256"]
                    or entry["fixed_pairs_sha256"] != self.fixed):
                raise ValueError(f"Epoch {entry['epoch']} data/manifest checksum differs")

    def records(self, epoch):
        if not 1 <= epoch <= self.epochs:
            raise ValueError("Epoch outside configured training budget")
        entry = self.entries[epoch - 1]
        path = safe_member(self.root, entry["path"])
        if digest_file(path) != entry["sha256"]:
            raise ValueError("Epoch data changed after schedule verification")
        rows = read_records(path)
        ids = [row["instance_id"] for row in rows]
        if len(ids) != len(set(ids)) or len(ids) != entry["issues"]:
            raise ValueError("Epoch contains missing or duplicate issues")
        if self.issue_ids is None:
            self.issue_ids = ids
        if ids != self.issue_ids or fixed_fingerprint(rows) != self.fixed:
            raise ValueError("Epoch issue order or fixed training content changed")
        if any(row["strategy"] != self.strategy for row in rows):
            raise ValueError("Epoch strategy differs from the requested arm")
        return rows

    def audit(self, epoch):
        return dict(self.entries[epoch - 1])
