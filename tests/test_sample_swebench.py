"""Check reproducibility and failure handling for local issue selection."""

import runpy
from pathlib import Path

import pyarrow as arrow
import pyarrow.parquet as parquet
import pytest

sample_splits = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts/sample_swebench.py")
)["sample_splits"]


def write_inputs(root: Path) -> None:
    root.mkdir()
    for split in ("train", "dev"):
        parquet.write_table(
            arrow.table({
                "instance_id": [f"{split}-{i}" for i in range(12)],
                "payload": list(range(12)),
            }),
            root / f"{split}.parquet",
        )


def test_sample_is_reproducible_and_preserves_columns(tmp_path: Path) -> None:
    source = tmp_path / "raw"
    write_inputs(source)
    first = sample_splits(source, tmp_path / "a", 6, 4, 42)
    second = sample_splits(source, tmp_path / "b", 6, 4, 42)
    assert first == second
    for split, count in (("train", 6), ("dev", 4)):
        indices = first["splits"][split]["row_indices"]
        assert len(set(indices)) == count
        assert indices == sorted(indices)
        table = parquet.read_table(tmp_path / "a" / f"{split}.parquet")
        assert table.column("payload").to_pylist() == indices
    with pytest.raises(FileExistsError):
        sample_splits(source, tmp_path / "a", 6, 4)


@pytest.mark.parametrize("count", [0, 13])
def test_invalid_counts_create_no_output(tmp_path: Path, count: int) -> None:
    source = tmp_path / "raw"
    write_inputs(source)
    with pytest.raises(ValueError):
        sample_splits(source, tmp_path / "output", 6, count)
    assert not (tmp_path / "output").exists()
