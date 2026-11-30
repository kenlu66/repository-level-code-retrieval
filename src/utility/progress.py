"""Dependency-free progress display for issue preprocessing."""

import sys
import time
from collections.abc import Iterator, Sequence
from typing import TypeVar

T = TypeVar("T")


def _duration(seconds: float) -> str:
    minutes, seconds = divmod(max(0, int(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def progress(items: Sequence[T], label: str) -> Iterator[T]:
    """Track completed items; ETA uses average elapsed time per item.

    Terminals refresh one line at most once a second. Redirected logs receive
    a summary at most every 30 seconds, plus initial and final summaries.
    Long individual items only update after they finish. Exceptions propagate.
    """
    stream = sys.stderr
    terminal = stream.isatty()
    total = len(items)
    started = time.monotonic()
    last_display = started
    completed = 0

    def display() -> None:
        elapsed = time.monotonic() - started
        fraction = completed / total if total else 1.0
        filled = int(20 * fraction)
        bar = "#" * filled + "-" * (20 - filled)
        eta = _duration(elapsed / completed * (total - completed)) if completed else "--:--:--"
        message = (
            f"{label} [{bar}] {completed}/{total} {fraction:6.1%} "
            f"elapsed {_duration(elapsed)} ETA {eta}"
        )
        stream.write(("\r" + message + "\x1b[K") if terminal else message + "\n")
        stream.flush()

    display()
    try:
        for item in items:
            yield item
            completed += 1
            now = time.monotonic()
            if completed < total and now - last_display >= (1 if terminal else 30):
                display()
                last_display = now
    finally:
        if total:
            display()
        if terminal:
            stream.write("\n")
            stream.flush()
