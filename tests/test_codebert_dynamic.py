"""Portable offline checks for dynamic data preparation and epoch schedules."""

import json
import random
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from test_codebert_resampling import make_zip
from experiments.codebert.dynamic_sampling import (
    EpochPairSchedule, fixed_fingerprint, prepare_dynamic_dataset, read_records,
)
from experiments.codebert.resampling import build_resampled_dataset, digest_file


class DynamicDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.archive = self.root / "input.zip"
        make_zip(self.archive)
        self.static = self.root / "static"
        build_resampled_dataset(self.archive, self.static)
        self.instances = self.root / "train_instances.jsonl"
        with ZipFile(self.archive) as archive:
            self.instances.write_bytes(archive.read("prepared/train/instances.jsonl"))
        self.output = self.root / "dynamic"

    def prepare(self, **kwargs):
        return prepare_dynamic_dataset(self.static, self.instances, self.output, **kwargs)

    def test_first_epoch_and_static_dataset_are_preserved(self):
        before = {str(p.relative_to(self.static)): digest_file(p) for p in self.static.rglob("*") if p.is_file()}
        schedule = self.prepare(epochs=3)
        self.assertEqual(before, {str(p.relative_to(self.static)): digest_file(p) for p in self.static.rglob("*") if p.is_file()})
        for name, expected in before.items():
            self.assertEqual(digest_file(self.output / name), expected)
        for arm in ("hard", "mixed"):
            self.assertEqual(schedule["strategies"][arm][0]["path"], f"train/{arm}.jsonl")
            self.assertEqual((self.output / f"train/{arm}.jsonl").read_bytes(), (self.static / f"train/{arm}.jsonl").read_bytes())
        self.assertFalse((self.output / "test").exists())

    def test_epoch_refresh_preserves_fixed_pairs_and_changes_available_hard_sets(self):
        schedule = self.prepare(epochs=3)
        for arm in ("hard", "mixed"):
            entries = schedule["strategies"][arm]
            originals = read_records(self.static / f"train/{arm}.jsonl")
            fingerprint = fixed_fingerprint(originals)
            sets = []
            for entry in entries:
                records = read_records(self.output / entry["path"])
                self.assertEqual(fixed_fingerprint(records), fingerprint)
                self.assertEqual(entry["positive_pairs"], 22)
                self.assertEqual(entry["negative_pairs"], 66)
                first = records[0]
                sets.append({p["path"] for p in first["pairs"] if p["negative_source"] == "hard"})
                for original, updated in zip(originals, records, strict=True):
                    paths = [p["path"] for p in updated["pairs"]]
                    self.assertEqual(len(paths), len(set(paths)))
                    for a, b in zip(original["pairs"], updated["pairs"], strict=True):
                        if a["negative_source"] != "hard":
                            self.assertEqual(a, b)
                # The saturated issue cannot expose additional hard files.
                old = {p["path"] for p in originals[1]["pairs"] if p["negative_source"] == "hard"}
                new = {p["path"] for p in records[1]["pairs"] if p["negative_source"] == "hard"}
                self.assertEqual(old, new)
            self.assertGreater(len(set.union(*sets)), len(sets[0]))

    def test_reproducible_without_touching_global_rng(self):
        state = random.getstate()
        self.prepare(epochs=2)
        self.assertEqual(random.getstate(), state)
        second = self.root / "second"
        prepare_dynamic_dataset(self.static, self.instances, second, epochs=2)
        for path in self.output.rglob("*"):
            if path.is_file():
                self.assertEqual(path.read_bytes(), (second / path.relative_to(self.output)).read_bytes())

    def test_schedule_checks_data_and_budget(self):
        self.prepare(epochs=3)
        schedule = EpochPairSchedule(self.output / "epoch_schedule.json", "hard", 2,
                                     first_pairs=self.output / "train/hard.jsonl",
                                     dev_instances=self.output / "dev/instances.jsonl")
        self.assertEqual(len(schedule.records(1)), 2)
        self.assertEqual(len(schedule.records(2)), 2)
        with self.assertRaises(ValueError):
            schedule.records(3)
        entry = schedule.entries[1]
        with (self.output / entry["path"]).open("a") as stream:
            stream.write("\n")
        with self.assertRaisesRegex(ValueError, "changed"):
            schedule.records(2)

    def test_wrong_seed_snapshot_budget_and_existing_output_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Seed"):
            self.prepare(seed=43)
        self.assertFalse(self.output.exists())
        self.prepare(epochs=2)
        with self.assertRaises(FileExistsError):
            self.prepare(epochs=2)
        for epochs in (None, 0, 3):
            with self.assertRaises(ValueError):
                EpochPairSchedule(self.output / "epoch_schedule.json", "hard", epochs,
                                  first_pairs=self.output / "train/hard.jsonl",
                                  dev_instances=self.output / "dev/instances.jsonl")

    def test_failure_does_not_publish_partial_output(self):
        with self.instances.open("a") as stream:
            stream.write("\n")
        with self.assertRaises(ValueError):
            self.prepare()
        self.assertFalse(self.output.exists())
        self.assertFalse(list(self.root.glob(".dynamic-pool-*")))

    def test_unicode_queries_survive_refresh_without_input_changes(self):
        archive = self.root / "unicode.zip"
        def add_unicode(members):
            for name in ("train/instances.jsonl", "train/random.jsonl", "train/hard.jsonl", "train/mixed.jsonl"):
                rows = [json.loads(line) for line in members[name].splitlines()]
                for row in rows:
                    row["query"] = "Parser failure for café input"
                members[name] = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
        make_zip(archive, corrupt=add_unicode)
        static = self.root / "unicode_static"
        build_resampled_dataset(archive, static)
        snapshots = self.root / "unicode_instances.jsonl"
        with ZipFile(archive) as source:
            snapshots.write_bytes(source.read("prepared/train/instances.jsonl"))
        output = self.root / "unicode_dynamic"
        prepare_dynamic_dataset(static, snapshots, output, epochs=2)
        rows = read_records(output / "epochs/epoch_002/hard.jsonl")
        assert all(row["query"] == "Parser failure for café input" for row in rows)


if __name__ == "__main__":
    unittest.main()
