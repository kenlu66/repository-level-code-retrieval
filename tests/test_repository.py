import re
import subprocess
from pathlib import Path

import pytest

from utility.repository import (
    get_repo_path,
    is_candidate,
    list_files,
    read_file,
)


def run(*command: str, cwd: Path) -> str:
    """Run a test setup command and return stripped standard output."""
    result = subprocess.run(
        command,
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


@pytest.fixture
def bare_repository(tmp_path: Path) -> tuple[Path, str]:
    """Create a small bare repository and return it with its commit SHA."""
    source = tmp_path / "source"
    source.mkdir()
    run("git", "init", cwd=source)
    run("git", "config", "user.name", "Test User", cwd=source)
    run("git", "config", "user.email", "test@example.com", cwd=source)

    (source / "src").mkdir()
    (source / "src" / "example.py").write_text(
        '"""Example module."""\nVALUE = 1\n', encoding="utf-8"
    )
    (source / "tests").mkdir()
    (source / "tests" / "test_example.py").write_text(
        "def test_value():\n    assert True\n", encoding="utf-8"
    )
    (source / "README.md").write_text("example\n", encoding="utf-8")
    run("git", "add", ".", cwd=source)
    run("git", "commit", "-m", "Add example files", cwd=source)
    commit = run("git", "rev-parse", "HEAD", cwd=source)

    bare = tmp_path / "owner__repo.git"
    run("git", "clone", "--bare", str(source), str(bare), cwd=tmp_path)
    return bare, commit


def test_get_repo_path() -> None:
    """GitHub identifiers should map to the downloader's directory naming."""
    assert get_repo_path("owner/repo", Path("repos")) == Path(
        "repos/owner__repo.git"
    )


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("src/parser.py", True),
        ("src/parser.PY", True),
        ("tests/test_parser.py", False),
        ("src/parser_test.py", False),
        ("docs/conf.py", False),
        ("README.md", False),
    ],
)
def test_is_candidate(path: str, expected: bool) -> None:
    """Candidate filtering should include source and exclude non-source paths."""
    assert is_candidate(path) is expected


def test_list_and_read_files_from_bare_repository(
    bare_repository: tuple[Path, str],
) -> None:
    """Tree listing and source reading should work without a worktree."""
    repo_path, commit = bare_repository

    paths = list_files(repo_path, commit)

    assert paths == ["README.md", "src/example.py", "tests/test_example.py"]
    assert read_file(repo_path, commit, "src/example.py") == (
        '"""Example module."""\nVALUE = 1\n'
    )


def test_list_files_reports_missing_repository(tmp_path: Path) -> None:
    """Repository lookup failures should identify the missing path."""
    missing = tmp_path / "missing.git"
    with pytest.raises(FileNotFoundError, match=re.escape(str(missing))):
        list_files(missing, "a" * 40)
