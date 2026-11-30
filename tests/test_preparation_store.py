"""Interrupted runs should preserve complete records and avoid duplicate pairs."""

import json
import runpy
from pathlib import Path

import pytest

from experiments.codebert.preparation_store import RecordStore, ResumeConflictError

ROOT = Path(__file__).resolve().parents[1]


def test_store_repairs_partial_tail_and_does_not_duplicate(tmp_path):
    path = tmp_path / 'records.jsonl'
    record = {'instance_id': 'one', 'value': 1}
    path.write_bytes(json.dumps(record).encode() + b'\n{"instance_id":')
    store = RecordStore(path)
    try:
        assert store.get('one') == record
        store.put(record)
        store.put({'instance_id': 'two', 'value': 2})
        with pytest.raises(ResumeConflictError):
            store.put({'instance_id': 'one', 'value': 3})
    finally:
        store.close()
    assert len(path.read_text().splitlines()) == 2


def test_store_rejects_corrupt_complete_line(tmp_path):
    path = tmp_path / 'records.jsonl'
    path.write_text('broken\n')
    with pytest.raises(ValueError, match='Invalid complete'):
        RecordStore(path)
    assert path.read_text() == 'broken\n'


def test_training_resume_reuses_sources_and_repairs_missing_arm(tmp_path, monkeypatch):
    fixture = runpy.run_path(str(ROOT / 'scripts/smoke_codebert.py'))
    raw, repos = fixture['make_fixture'](tmp_path)
    script = runpy.run_path(str(ROOT / 'scripts/prepare_codebert.py'))
    main = script['main']
    output = tmp_path / 'prepared'
    arguments = ['prepare', '--data-dir', str(raw), '--repo-dir', str(repos),
                 '--output-dir', str(output), '--cache-dir', str(tmp_path / 'cache'),
                 '--limit', '1']
    monkeypatch.setattr('sys.argv', arguments)
    assert main() == 0
    original = {p.name: p.read_bytes() for p in output.glob('*.jsonl')}
    (output / 'mixed.jsonl').write_bytes(original['mixed.jsonl'][:20])

    def no_source_reads(*args, **kwargs):
        raise AssertionError('Completed issue must not reread Git sources')

    monkeypatch.setitem(main.__globals__, 'prepare_instance', no_source_reads)
    monkeypatch.setattr('sys.argv', arguments + ['--resume'])
    assert main() == 0
    assert original == {p.name: p.read_bytes() for p in output.glob('*.jsonl')}
    assert json.loads((output / 'manifest.json').read_text())['retained'] == 1
