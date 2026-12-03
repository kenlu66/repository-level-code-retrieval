"""Prepared-data resampling invariants; run with unittest, no ML dependencies."""

import copy
import hashlib
import json
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from experiments.codebert.resampling import build_resampled_dataset, bundle_dataset
from experiments.codebert.sampling import (
    STRATEGIES, resample_prepared_hard, sample_negatives, validate_prepared_training_record,
)


def fixture(iid="train-1", gold_count=2):
    paths = [f"src/file{i:03}.py" for i in range(80)]
    gold = paths[:gold_count]
    instance = {
        "instance_id": iid, "repo": "example/repo", "base_commit": "a" * 40,
        "query": "parser error", "gold_files": gold, "candidate_count": len(paths),
        "bm25_ranking": [{"path": path, "rank": index, "score": 100 - index}
                          for index, path in enumerate(paths[:30], start=1)],
    }
    arms = {}
    needed = set(gold) | set(paths[:30])
    for arm in STRATEGIES:
        sample = sample_negatives(iid, paths, gold, paths[:30], arm)
        pairs = [{"path": path, "file_summary": path + "\ndef parse(value)",
                  "label": 1, "negative_source": None} for path in gold]
        pairs.extend({"path": item.path, "file_summary": item.path + "\ndef parse(value)",
                      "label": 0, "negative_source": item.source} for item in sample.negatives)
        needed.update(pair["path"] for pair in pairs)
        arms[arm] = {**{key: instance[key] for key in ("instance_id", "repo", "base_commit", "query")},
                     "strategy": arm, "seed": 42, "negatives_per_positive": 3,
                     "requested_hard": sample.requested_hard, "selected_hard": sample.selected_hard,
                     "fallback_count": sample.fallback_count, "pairs": pairs}
    instance["summaries"] = [{"path": path, "text": path + "\ndef parse(value)",
                              "parse_status": "ok", "source_sha256": "b" * 64, "version": "ast-v1"}
                             for path in sorted(needed)]
    return instance, arms


def make_zip(path, *, corrupt=None):
    rows = [fixture(), fixture("train-fallback", gold_count=20)]
    train_manifest = {
        "split": "train", "seed": 42, "summary_policy": "ast-v1", "retained": len(rows),
        "selected_ids": [instance["instance_id"] for instance, _ in rows],
        "positive_pairs_per_condition": 22, "negative_pairs_per_condition": 66,
        "fallback_negatives": {arm: sum(arms[arm]["fallback_count"] for _, arms in rows)
                               for arm in STRATEGIES},
    }
    dev, _ = fixture("dev-1")
    dev_manifest = {"split": "dev", "summary_policy": "ast-v1", "retained": 1}
    members = {
        "train/manifest.json": json.dumps(train_manifest).encode(),
        "train/instances.jsonl": b"".join((json.dumps(instance) + "\n").encode() for instance, _ in rows),
        "dev/manifest.json": json.dumps(dev_manifest).encode(),
        "dev/instances.jsonl": (json.dumps(dev) + "\n").encode(),
    }
    for arm in STRATEGIES:
        members[f"train/{arm}.jsonl"] = b"".join((json.dumps(arms[arm]) + "\n").encode() for _, arms in rows)
    if corrupt:
        corrupt(members)
    with ZipFile(path, "w") as archive:
        for member, value in members.items():
            archive.writestr("prepared/" + member, value)
        # This is deliberately invalid JSON: the generator must not read Test.
        archive.writestr("prepared/test/instances.jsonl", b"NOT TO BE READ")
        archive.writestr("../../unexpected.txt", b"NOT TO BE EXTRACTED")
    return members


class ResampleRecordTests(unittest.TestCase):
    def test_hard_is_reproducible_seed_sensitive_and_input_is_unchanged(self):
        instance, arms = fixture()
        original = copy.deepcopy(arms["hard"])
        first, detail = resample_prepared_hard(original, instance)
        self.assertEqual((first, detail), resample_prepared_hard(original, instance))
        self.assertEqual(original, arms["hard"])
        other, _ = resample_prepared_hard(original, instance, seed=43)
        self.assertNotEqual(first["pairs"], other["pairs"])
        self.assertTrue(detail["changed"])
        self.assertTrue(set(detail["new_hard_paths"]) <= set(item["path"] for item in instance["bm25_ranking"]))

    def test_mixed_preserves_all_nonhard_slots_and_avoids_their_paths(self):
        instance, arms = fixture()
        changed, detail = resample_prepared_hard(arms["mixed"], instance)
        for old, new in zip(arms["mixed"]["pairs"], changed["pairs"], strict=True):
            if old["negative_source"] != "hard":
                self.assertEqual(old, new)
        paths = [pair["path"] for pair in changed["pairs"]]
        self.assertEqual(len(paths), len(set(paths)))
        self.assertEqual(changed["requested_hard"], arms["mixed"]["requested_hard"])
        self.assertEqual(detail["selected_hard"], arms["mixed"]["selected_hard"])

    def test_saturated_pool_keeps_hard_set_and_original_fallback(self):
        instance, arms = fixture(gold_count=20)
        for arm in ("hard", "mixed"):
            self.assertGreater(arms[arm]["fallback_count"], 0)
            changed, detail = resample_prepared_hard(arms[arm], instance)
            self.assertFalse(detail["changed"])
            self.assertFalse(detail["selection_can_change"])
            self.assertEqual(changed["pairs"], arms[arm]["pairs"])

    def test_record_processing_order_does_not_change_draws(self):
        a, aa = fixture("a")
        b, bb = fixture("b")
        first = [resample_prepared_hard(aa["hard"], a), resample_prepared_hard(bb["hard"], b)]
        second = [resample_prepared_hard(bb["hard"], b), resample_prepared_hard(aa["hard"], a)]
        self.assertEqual(first, list(reversed(second)))

    def test_random_record_is_rejected_for_resampling(self):
        instance, arms = fixture()
        with self.assertRaises(ValueError):
            resample_prepared_hard(arms["random"], instance)

    def test_bad_alignment_summary_duplicates_and_counts_are_rejected(self):
        instance, arms = fixture()
        for mutation in (
            lambda r: r.update(query="wrong issue"),
            lambda r: r["pairs"][0].update(file_summary="wrong summary"),
            lambda r: r["pairs"][1].update(path=r["pairs"][0]["path"]),
            lambda r: r.update(selected_hard=999),
            lambda r: r["pairs"][-1].update(negative_source="unknown"),
        ):
            record = copy.deepcopy(arms["hard"])
            mutation(record)
            with self.assertRaises(ValueError):
                validate_prepared_training_record(record, instance)


class DatasetTests(unittest.TestCase):
    def test_archive_conversion_preserves_bytes_and_reproduces_all_outputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "input.zip"
            members = make_zip(archive)
            first, second = root / "first", root / "second"
            report = build_resampled_dataset(archive, first)
            build_resampled_dataset(archive, second)
            for path in first.rglob("*"):
                if path.is_file():
                    self.assertEqual(path.read_bytes(), (second / path.relative_to(first)).read_bytes())
            for arm in STRATEGIES:
                self.assertEqual((first / f"baseline/train/{arm}.jsonl").read_bytes(), members[f"train/{arm}.jsonl"])
            for member in ("train/random.jsonl", "dev/instances.jsonl", "dev/manifest.json"):
                self.assertEqual((first / member).read_bytes(), members[member])
            for name, digest in report["output_sha256"].items():
                self.assertEqual(hashlib.sha256((first / name).read_bytes()).hexdigest(), digest)
            self.assertFalse((first / "test").exists())
            self.assertFalse((root / "unexpected.txt").exists())
            self.assertEqual(report["train"]["positives_per_arm"], 22)
            self.assertEqual(report["dev"]["evaluated"], 1)
            bundle = root / "colab.tar.gz"
            bundle_dataset(first, bundle)
            with tarfile.open(bundle) as packed:
                self.assertEqual(set(packed.getnames()), {str(p.relative_to(first)) for p in first.rglob("*") if p.is_file()})
            with self.assertRaises(FileExistsError):
                build_resampled_dataset(archive, first)
            with self.assertRaises(FileExistsError):
                bundle_dataset(first, bundle)

    def test_failure_never_publishes_partial_dataset(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive, output = root / "input.zip", root / "output"
            def corrupt(members):
                members["train/hard.jsonl"] = b""
            make_zip(archive, corrupt=corrupt)
            with self.assertRaises(ValueError):
                build_resampled_dataset(archive, output)
            self.assertFalse(output.exists())
            self.assertFalse(list(root.glob(".codebert-resample-*")))

    def test_train_dev_overlap_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            def corrupt(members):
                dev = json.loads(members["dev/instances.jsonl"])
                dev["instance_id"] = "train-1"
                members["dev/instances.jsonl"] = (json.dumps(dev) + "\n").encode()
            archive = root / "input.zip"
            make_zip(archive, corrupt=corrupt)
            with self.assertRaisesRegex(ValueError, "overlap"):
                build_resampled_dataset(archive, root / "output")


if __name__ == "__main__":
    unittest.main()
