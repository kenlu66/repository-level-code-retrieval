"""Read files from local bare Git repositories."""

import re
import subprocess
import tokenize
from io import BytesIO
from pathlib import Path, PurePosixPath

COMMIT_PATTERN = re.compile(r"[0-9a-fA-F]{40}")
EXCLUDED_COMPONENTS = frozenset(
    {"test", "tests", "testing", "docs", "documentation"}
)


def get_repo_path(repo: str, repo_dir: Path) -> Path:
    """Map a GitHub repository name to its local bare-repository path.

    Args:
        repo: Repository identifier in ``owner/name`` form.
        repo_dir: Directory containing downloaded bare repositories.

    Returns:
        A path such as ``repo_dir/owner__name.git``.

    Raises:
        ValueError: If ``repo`` is not in ``owner/name`` form.
    """
    parts = repo.split("/")
    if len(parts) != 2 or not all(parts):
        raise ValueError(f"Invalid GitHub repository name: {repo!r}")
    return repo_dir / f"{parts[0]}__{parts[1]}.git"


def _validate_commit(commit: str) -> None:
    """Require a full hexadecimal commit SHA before passing it to Git."""
    if not COMMIT_PATTERN.fullmatch(commit):
        raise ValueError(f"Expected a full 40-character commit SHA, got {commit!r}")


def _run_git(repo_path: Path, arguments: list[str]) -> bytes:
    """Run a read-only Git command against a bare repository.

    Args:
        repo_path: Filesystem path to the bare repository.
        arguments: Git subcommand and arguments placed after ``--git-dir``.

    Returns:
        Raw standard-output bytes from Git.

    Raises:
        FileNotFoundError: If ``repo_path`` does not exist.
        RuntimeError: If Git exits unsuccessfully.
    """
    if not repo_path.is_dir():
        raise FileNotFoundError(f"Bare repository not found: {repo_path}")
    command = ["git", f"--git-dir={repo_path}", *arguments]
    try:
        result = subprocess.run(command, check=True, capture_output=True)
    except subprocess.CalledProcessError as error:
        stderr = error.stderr.decode("utf-8", errors="replace").strip()
        detail = f": {stderr}" if stderr else ""
        raise RuntimeError(
            f"Git command failed for {repo_path}: {' '.join(arguments)}{detail}"
        ) from error
    return result.stdout


def list_files(repo_path: Path, commit: str) -> list[str]:
    """List every tracked path in a commit without creating a worktree.

    Args:
        repo_path: Filesystem path to the bare repository.
        commit: Full 40-character commit SHA to inspect.

    Returns:
        Repository-relative paths in Git tree order.
    """
    _validate_commit(commit)
    output = _run_git(
        repo_path,
        ["ls-tree", "-r", "-z", "--name-only", commit],
    )
    return [
        path.decode("utf-8", errors="surrogateescape")
        for path in output.split(b"\0")
        if path
    ]


def is_candidate(path: str) -> bool:
    """Decide whether a tracked path is an eligible source-file candidate.

    A candidate must be a Python file outside known test and documentation
    directories. Test-style filenames are excluded even outside those
    directories.

    Args:
        path: POSIX-style path relative to the repository root.

    Returns:
        ``True`` when the file should enter the localization corpus.
    """
    parsed_path = PurePosixPath(path)
    lowered_parts = tuple(part.lower() for part in parsed_path.parts)
    filename = parsed_path.name.lower()

    if parsed_path.is_absolute() or ".." in parsed_path.parts:
        return False
    if parsed_path.suffix.lower() != ".py":
        return False
    if EXCLUDED_COMPONENTS.intersection(lowered_parts[:-1]):
        return False
    if filename.startswith("test_") or filename.endswith("_test.py"):
        return False
    return True


def read_file(repo_path: Path, commit: str, path: str) -> str:
    """Read and decode one file from a commit without checking it out.

    Python's encoding-cookie rules are used when possible. Invalid or unknown
    encodings fall back to UTF-8 with replacement characters so a single bad
    file does not stop repository preprocessing.

    Args:
        repo_path: Filesystem path to the bare repository.
        commit: Full 40-character commit SHA containing the file.
        path: POSIX-style path relative to the repository root.

    Returns:
        Decoded file contents.

    Raises:
        ValueError: If ``commit`` or ``path`` is invalid.
        FileNotFoundError: If the bare repository does not exist.
        RuntimeError: If Git cannot read the requested file.
    """
    _validate_commit(commit)
    if not path or path.startswith("/") or ".." in PurePosixPath(path).parts:
        raise ValueError(f"Invalid repository path: {path!r}")

    source = _run_git(repo_path, ["show", f"{commit}:{path}"])
    try:
        encoding, _ = tokenize.detect_encoding(BytesIO(source).readline)
        return source.decode(encoding)
    except (LookupError, SyntaxError, UnicodeDecodeError):
        return source.decode("utf-8", errors="replace")
