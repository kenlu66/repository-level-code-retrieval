"""Append-only prepared records that can survive interrupted preprocessing."""

import json
from pathlib import Path


class ResumeConflictError(Exception):
    """Existing output conflicts with the requested run; abort rather than skip."""


class RecordStore:
    """Index JSONL offsets, repair an incomplete final line, and flush writes.

    Only use after the previous writer has stopped. Complete malformed records
    or conflicting duplicate IDs raise instead of silently discarding data.
    """

    def __init__(self, path: Path) -> None:
        self.file = path.open("a+b")
        self.offsets = {}
        try:
            self.file.seek(0)
            while True:
                offset = self.file.tell()
                line = self.file.readline()
                if not line:
                    break
                try:
                    record = json.loads(line)
                except (ValueError, UnicodeDecodeError):
                    if line.endswith(b"\n"):
                        raise ValueError(f"Invalid complete JSONL record: {path}")
                    self.file.truncate(offset)
                    break
                key = record["instance_id"]
                if key in self.offsets:
                    raise ValueError(f"Duplicate instance ID in {path}: {key}")
                self.offsets[key] = offset
                if not line.endswith(b"\n"):
                    self.file.write(b"\n")
            self.file.flush()
        except BaseException:
            self.file.close()
            raise

    def get(self, key: str) -> dict | None:
        """Read one indexed record without retaining the whole corpus in RAM."""
        if key not in self.offsets:
            return None
        self.file.seek(self.offsets[key])
        return json.loads(self.file.readline())

    def put(self, record: dict) -> None:
        """Append a new record, or verify an already written record is identical."""
        key = record["instance_id"]
        encoded = (json.dumps(record, ensure_ascii=False) + "\n").encode()
        existing = self.get(key)
        if existing is not None:
            if existing != json.loads(encoded):
                raise ResumeConflictError(f"Resume record changed for {key}; use a fresh output directory")
            return
        self.file.seek(0, 2)
        offset = self.file.tell()
        self.file.write(encoded)
        self.file.flush()
        self.offsets[key] = offset

    def close(self) -> None:
        """Close the JSONL file."""
        self.file.close()
