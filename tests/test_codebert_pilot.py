"""Pilot selection and optimized preprocessing preserve the baseline protocol."""

import importlib.util
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiments.bm25.run import run_instance
from experiments.codebert import pilot
from utility.repository import read_file
from utility.swebench import load_instances


def fixture_module():
    path = Path(__file__).resolve().parents[1] / "scripts/smoke_codebert.py"
    spec = importlib.util.spec_from_file_location("pilot_fixture", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_batch_sources_and_cached_preprocessing_match_baseline(tmp_path, monkeypatch):
    raw, repos = fixture_module().make_fixture(tmp_path)
    instance = load_instances("train", raw)[0]
    repo = repos / "smoke__repo.git"
    paths, sources, timings = pilot.read_sources_batch(repo, instance.base_commit)
    assert len(paths) == len(sources) == timings["candidate_count"] == 37
    assert sources == [read_file(repo, instance.base_commit, path) for path in paths]
    result, timing = pilot.prepare_profiled(instance, tmp_path)
    baseline = run_instance(instance, repos)
    assert result.bm25_ranking == baseline.ranking
    assert result.gold_files == baseline.gold_files
    assert timing["cache_hit"] is False
    def should_not_read(*args):
        raise AssertionError("Cache hit must not reread source")
    monkeypatch.setattr(pilot, "read_sources_batch", should_not_read)
    repeated, timing = pilot.prepare_profiled(instance, tmp_path)
    assert repeated == result and timing["cache_hit"] is True


@pytest.mark.parametrize("revision", [None, "b" * 40])
def test_subset_pins_revision_preserves_order_and_never_reads_test(tmp_path, monkeypatch, revision):
    huggingface_hub = pytest.importorskip("huggingface_hub")
    source = tmp_path / "source.parquet"
    rows = [{"instance_id": f"issue-{i}", "repo": "owner/repo", "base_commit": "a" * 40,
             "problem_statement": str(i), "patch": ""} for i in range(20)]
    pq.write_table(pa.Table.from_pylist(rows), source)
    opened = []
    class FakeApi:
        def dataset_info(self, name, revision=None):
            assert revision in (None, "b" * 40)
            return type("Info", (), {"sha": "b" * 40})()
        def list_repo_files(self, *args, **kwargs):
            assert kwargs["revision"] == "b" * 40
            return [f"data/{s}-00000.parquet" for s in ["train", "dev", "test"]]
    class FakeFs:
        def open(self, path, *args, **kwargs):
            opened.append(path)
            return source.open("rb")
    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    monkeypatch.setattr(huggingface_hub, "HfFileSystem", FakeFs)
    root = tmp_path / "pilot"
    result = pilot.select_subset(root, train_count=10, dev_count=5, revision=revision)
    assert result["revision"] == "b" * 40
    assert result["splits"]["train"]["instance_ids"] == [f"issue-{i}" for i in range(10)]
    assert len(opened) == 2 and not any("test-" in path for path in opened)
    assert all("@" + "b" * 40 in path for path in opened)
    assert len(load_instances("dev", root / "raw")) == 5
    with pytest.raises(FileExistsError):
        pilot.select_subset(root)


def test_snapshot_rejects_untrusted_identifiers_without_running_git(tmp_path):
    from utility.swebench import SweBenchInstance
    invalid = SweBenchInstance("bad", "../repo", "a" * 40, "", "")
    with pytest.raises(ValueError, match="Invalid repository"):
        pilot.ensure_snapshot(invalid, tmp_path / "repos")
    assert not (tmp_path / "repos").exists()


def test_batch_reader_preserves_encoding_cookies_and_replacement_fallback(monkeypatch):
    blobs = [b"# coding: latin-1\nname = 'caf\xe9'\n", b"name = '\xff'\n"]
    objects = [b"a" * 40, b"b" * 40]
    tree = b"".join(b"100644 blob " + oid + b"\t" + path + b"\0"
                    for oid, path in zip(objects, [b"latin.py", b"invalid.py"]))
    def fake_git(repo, *args, input_bytes=None):
        if args[0] == "ls-tree":
            return tree
        assert args == ("cat-file", "--batch")
        assert input_bytes == b"\n".join(objects) + b"\n"
        return b"".join(oid + b" blob " + str(len(blob)).encode() + b"\n" + blob + b"\n"
                        for oid, blob in zip(objects, blobs))
    monkeypatch.setattr(pilot, "git_bytes", fake_git)
    paths, sources, _ = pilot.read_sources_batch(Path("unused"), "c" * 40)
    assert paths == ["latin.py", "invalid.py"]
    assert "caf\u00e9" in sources[0]
    assert "\ufffd" in sources[1]


def test_cli_rejects_modified_subset_before_fetching(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1] / "scripts/pilot_codebert.py"
    spec = importlib.util.spec_from_file_location("pilot_cli", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw/train.parquet").write_bytes(b"modified")
    (tmp_path / "selection.json").write_text(json.dumps({"splits": {"train": {"parquet_sha256": "incorrect"}}}))
    monkeypatch.setattr("sys.argv", [str(script), "snapshots", "--root", str(tmp_path)])
    with pytest.raises(ValueError, match="pinned selection"):
        module.main()
