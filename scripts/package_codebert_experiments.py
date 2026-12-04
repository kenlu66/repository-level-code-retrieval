"""Create a local source release with hashes, without using Git or any network."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]


def package_source(output):
    output = Path(output)
    files = []
    for directory in ("src", "scripts", "tests"):
        files.extend(path for path in (ROOT / directory).rglob("*.py") if "__pycache__" not in path.parts)
    files.extend(ROOT / name for name in (
        "README.md", "COLAB_POOL_UNIFORM.md", "DYNAMIC_POOL_UNIFORM.md",
        "colab_pool_uniform.ipynb", "colab_dynamic_pool_uniform.ipynb",
        "TEST_EVALUATION.md", "colab_test_evaluation.ipynb",
        "requirements-codebert-neural.txt", "requirements-codebert-smoke.txt", "pyproject.toml", "uv.lock",
    ))
    files = sorted(set(files))
    snapshot = {"format": "codebert_sampling_source_v1",
                "samplers": ["ranked", "pool_uniform_v1", "dynamic_pool_uniform_v1"],
                "files_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}}
    output.parent.mkdir(parents=True, exist_ok=True)
    archive = ZipFile(output, "x", compression=ZIP_DEFLATED)
    try:
        with archive:
            for path in files:
                archive.write(path, "cs7643-project/" + str(path.relative_to(ROOT)))
            archive.writestr("cs7643-project/CODE_SNAPSHOT.json", json.dumps(snapshot, indent=2) + "\n")
        with ZipFile(output) as verified:
            for member, expected in snapshot["files_sha256"].items():
                if hashlib.sha256(verified.read("cs7643-project/" + member)).hexdigest() != expected:
                    raise ValueError("A source file changed during packaging")
    except BaseException:
        output.unlink(missing_ok=True)
        raise
    return snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    snapshot = package_source(args.output)
    print(json.dumps({"output": str(args.output.resolve()), "files": len(snapshot["files_sha256"]) + 1}, indent=2))


if __name__ == "__main__":
    main()
