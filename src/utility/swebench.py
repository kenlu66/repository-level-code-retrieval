"""Load SWE-bench records from local Parquet files."""

from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as parquet

AVAILABLE_SPLITS = frozenset({"train", "dev", "test"})
REQUIRED_COLUMNS = (
    "instance_id",
    "repo",
    "base_commit",
    "problem_statement",
    "patch",
)


@dataclass(frozen=True)
class SweBenchInstance:
    """Fields needed by file-localization experiments."""

    instance_id: str
    repo: str
    base_commit: str
    problem_statement: str
    patch: str


def load_instances(
    split: str,
    data_dir: Path,
    limit: int | None = None,
) -> list[SweBenchInstance]:
    """Load one SWE-bench split from ``data_dir/<split>.parquet``.

    Args:
        split: One of ``train``, ``dev``, or ``test``.
        data_dir: Directory containing the downloaded Parquet files.
        limit: Optional maximum number of rows to return.

    Returns:
        Instances in their original Parquet order, optionally truncated to
        ``limit`` rows.

    Raises:
        ValueError: If an argument or required field is invalid.
        FileNotFoundError: If the requested split has not been downloaded.
    """
    if split not in AVAILABLE_SPLITS:
        choices = ", ".join(sorted(AVAILABLE_SPLITS))
        raise ValueError(f"Unknown split {split!r}; expected one of: {choices}")
    if limit is not None and limit < 0:
        raise ValueError("limit must be non-negative")
    if limit == 0:
        return []

    parquet_path = data_dir / f"{split}.parquet"
    if not parquet_path.is_file():
        raise FileNotFoundError(
            f"SWE-bench split not found: {parquet_path}. "
            "Run scripts/download_data.py first."
        )

    schema_names = set(parquet.read_schema(parquet_path).names)
    missing_columns = set(REQUIRED_COLUMNS) - schema_names
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"{parquet_path} is missing required columns: {missing}")

    table = parquet.read_table(parquet_path, columns=list(REQUIRED_COLUMNS))
    if limit is not None:
        table = table.slice(0, limit)

    instances = []
    for row_index, row in enumerate(table.to_pylist()):
        missing_values = [name for name in REQUIRED_COLUMNS if row[name] is None]
        if missing_values:
            fields = ", ".join(missing_values)
            raise ValueError(
                f"{parquet_path} row {row_index} has null required fields: {fields}"
            )
        instances.append(SweBenchInstance(**row))
    return instances
