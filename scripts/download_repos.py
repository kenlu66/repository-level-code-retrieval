"""Bare-clone the repositories referenced by local SWE-bench Parquet files."""

import argparse
import json
import re
import shutil
import subprocess
import tempfile
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import pyarrow.parquet as parquet

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "swebench"
REPO_DIR = ROOT / "data" / "repos"
MANIFEST_PATH = REPO_DIR / "manifest.json"

AVAILABLE_SPLITS = ("train", "dev", "test")
COMMIT_PATTERN = re.compile(r"[0-9a-fA-F]{40}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Bare-clone repositories referenced by SWE-bench metadata."
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=AVAILABLE_SPLITS,
        default=list(AVAILABLE_SPLITS),
        help="Parquet splits to scan (default: train dev test).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List required repositories without cloning them.",
    )
    parser.add_argument(
        "--full-clone",
        action="store_true",
        help="Download all Git blobs now instead of fetching blobs on demand.",
    )
    parser.add_argument(
        "--update",
        action="store_true",
        help="Fetch branches and tags for bare repositories that already exist.",
    )
    return parser.parse_args()


def collect_repositories(splits: list[str]) -> dict[str, set[str]]:
    repositories: dict[str, set[str]] = defaultdict(set)

    for split in splits:
        parquet_path = RAW_DIR / f"{split}.parquet"
        if not parquet_path.exists():
            raise FileNotFoundError(
                f"Missing {parquet_path}. Run scripts/download_data.py first."
            )

        columns = parquet.read_table(
            parquet_path,
            columns=["repo", "base_commit"],
        ).to_pydict()
        for repo, commit in zip(
            columns["repo"], columns["base_commit"], strict=True
        ):
            if not repo or "/" not in repo:
                raise ValueError(f"Invalid repository name in {parquet_path}: {repo!r}")
            if not commit or not COMMIT_PATTERN.fullmatch(commit):
                raise ValueError(f"Invalid base commit for {repo}: {commit!r}")
            repositories[repo].add(commit.lower())

    return dict(sorted(repositories.items()))


def repository_path(repo: str) -> Path:
    return REPO_DIR / f"{repo.replace('/', '__')}.git"


def run_git(repo_path: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", f"--git-dir={repo_path}", *arguments],
        check=True,
        capture_output=True,
        text=True,
    )


def validate_bare_repository(repo_path: Path) -> None:
    try:
        result = run_git(repo_path, "rev-parse", "--is-bare-repository")
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"Existing path is not a Git repository: {repo_path}") from error
    if result.stdout.strip() != "true":
        raise RuntimeError(f"Existing repository is not bare: {repo_path}")


def clone_repository(repo: str, destination: Path, full_clone: bool) -> None:
    temporary_path = Path(
        tempfile.mkdtemp(prefix=f".{destination.stem}-", dir=REPO_DIR)
    )
    command = ["git", "clone", "--bare"]
    if not full_clone:
        command.append("--filter=blob:none")
    command.extend([f"https://github.com/{repo}.git", str(temporary_path)])

    try:
        subprocess.run(command, check=True)
        temporary_path.replace(destination)
    except BaseException:
        shutil.rmtree(temporary_path, ignore_errors=True)
        raise


def update_repository(repo_path: Path) -> None:
    subprocess.run(
        [
            "git",
            f"--git-dir={repo_path}",
            "fetch",
            "--prune",
            "origin",
            "+refs/heads/*:refs/heads/*",
            "+refs/tags/*:refs/tags/*",
        ],
        check=True,
    )


def find_missing_commits(repo_path: Path, commits: set[str]) -> list[str]:
    missing = []
    for commit in sorted(commits):
        result = subprocess.run(
            [
                "git",
                f"--git-dir={repo_path}",
                "cat-file",
                "-e",
                f"{commit}^{{commit}}",
            ],
            capture_output=True,
        )
        if result.returncode != 0:
            missing.append(commit)
    return missing


def save_manifest(manifest: dict) -> None:
    temporary_path = MANIFEST_PATH.with_suffix(".json.tmp")
    temporary_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(MANIFEST_PATH)


def main() -> None:
    args = parse_args()
    repositories = collect_repositories(args.splits)
    commit_count = sum(len(commits) for commits in repositories.values())
    print(
        f"Found {len(repositories)} unique repositories and "
        f"{commit_count:,} unique base commits."
    )

    if args.dry_run:
        for repo, commits in repositories.items():
            print(f"{repo}: {len(commits):,} commits")
        return

    REPO_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {
        "generated_at": datetime.now(UTC).isoformat(),
        "splits": args.splits,
        "repositories": {},
    }

    failures = 0
    for index, (repo, commits) in enumerate(repositories.items(), start=1):
        destination = repository_path(repo)
        print(f"[{index}/{len(repositories)}] {repo}")
        try:
            if destination.exists():
                validate_bare_repository(destination)
                print(f"  Reusing {destination}")
                if args.update:
                    print("  Fetching updated branches and tags ...")
                    update_repository(destination)
            else:
                clone_repository(repo, destination, args.full_clone)

            missing = find_missing_commits(destination, commits)
            status = "complete" if not missing else "missing_commits"
            if missing:
                failures += 1
                print(f"  Missing {len(missing):,} required commits")
            else:
                print(f"  Verified {len(commits):,} required commits")
            manifest["repositories"][repo] = {
                "path": str(destination.relative_to(ROOT)),
                "required_commits": len(commits),
                "missing_commits": missing,
                "status": status,
            }
        except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
            failures += 1
            print(f"  FAILED: {error}")
            manifest["repositories"][repo] = {
                "path": str(destination.relative_to(ROOT)),
                "required_commits": len(commits),
                "missing_commits": [],
                "status": "failed",
                "error": str(error),
            }
        save_manifest(manifest)

    print(f"Repository manifest written to {MANIFEST_PATH}")
    if failures:
        raise SystemExit(f"{failures} repositories require attention; see the manifest.")


if __name__ == "__main__":
    main()
