"""Progress must preserve inputs and avoid flooding redirected logs."""

from utility import progress as module


def test_progress_throttles_logs_and_estimates_remaining_time(monkeypatch, capsys):
    current = [0.0]
    monkeypatch.setattr(module.time, "monotonic", lambda: current[0])
    seen = []
    for item in module.progress([1, 2, 3, 4], "Prepare train"):
        seen.append(item)
        current[0] += 15
    lines = capsys.readouterr().err.splitlines()
    assert seen == [1, 2, 3, 4]
    assert len(lines) == 3
    assert "0/4" in lines[0]
    assert "2/4" in lines[1] and "ETA 00:00:30" in lines[1]
    assert "4/4" in lines[2] and "ETA 00:00:00" in lines[2]


def test_progress_handles_empty_input(capsys):
    assert list(module.progress([], "Empty")) == []
    assert "0/0" in capsys.readouterr().err
