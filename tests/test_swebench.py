from pathlib import Path

import pyarrow as arrow
import pyarrow.parquet as parquet
import pytest

from utility.swebench import SweBenchInstance, load_instances


def write_split(path: Path) -> None:
    """Write a minimal two-row SWE-bench Parquet fixture."""
    table = arrow.table(
        {
            "instance_id": ["owner__repo-1", "owner__repo-2"],
            "repo": ["owner/repo", "owner/repo"],
            "base_commit": ["a" * 40, "b" * 40],
            "problem_statement": ["first problem", "second problem"],
            "patch": ["first patch", "second patch"],
        }
    )
    parquet.write_table(table, path)


def test_load_instances_reads_rows_and_honors_limit(tmp_path: Path) -> None:
    """The loader should preserve row values and apply the requested limit."""
    write_split(tmp_path / "dev.parquet")

    instances = load_instances("dev", tmp_path, limit=1)

    assert instances == [
        SweBenchInstance(
            instance_id="owner__repo-1",
            repo="owner/repo",
            base_commit="a" * 40,
            problem_statement="first problem",
            patch="first patch",
        )
    ]


def test_load_instances_rejects_unknown_split(tmp_path: Path) -> None:
    """The loader should reject names outside the official three splits."""
    with pytest.raises(ValueError, match="Unknown split"):
        load_instances("validation", tmp_path)


def test_load_instances_reports_missing_file(tmp_path: Path) -> None:
    """A missing local split should produce an actionable error."""
    with pytest.raises(FileNotFoundError, match="download_data.py"):
        load_instances("dev", tmp_path)
