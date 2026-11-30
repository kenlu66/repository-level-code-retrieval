#!/usr/bin/env bash
# Package data locally. Does not prepare data, upload, or start Colab.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  bash scripts/pack_colab_data.sh prepared SOURCE_DIR OUTPUT.tar.gz
  bash scripts/pack_colab_data.sh raw SOURCE_DIR OUTPUT.tar.gz

prepared: Package train/{manifest.json,random.jsonl,hard.jsonl,mixed.jsonl}
          and dev/{manifest.json,instances.jsonl} for remote training.
raw:      Package raw/swebench/{train.parquet,dev.parquet,manifest.json}
          and repos/ for remote preprocessing. Excludes test data and caches.

Examples (run from the project root):
  bash scripts/pack_colab_data.sh prepared ./colab_export /tmp/codebert-data.tar.gz
  bash scripts/pack_colab_data.sh raw /workspace/data/swebench /tmp/swebench-inputs.tar.gz

SOURCE_DIR must already exist. OUTPUT must not exist and must be outside
SOURCE_DIR. Raw Git repositories may still fetch missing objects on demand.
No CodeBERT model weights or project code are included.
EOF
}

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    usage
    exit 0
fi
if [[ $# -ne 3 ]]; then
    usage >&2
    exit 2
fi

mode=$1
source_dir=$(realpath -e -- "$2")
output_dir=$(dirname -- "$3")
output_dir=$(realpath -e -- "$output_dir")
output="$output_dir/$(basename -- "$3")"

if [[ ! -d "$source_dir" ]]; then
    echo "Source must be a directory: $source_dir" >&2
    exit 1
fi
if [[ -e "$output" || -L "$output" ]]; then
    echo "Refusing to overwrite: $output" >&2
    exit 1
fi
if [[ "$output" == "$source_dir/"* ]]; then
    echo "Output must be outside the source directory." >&2
    exit 1
fi

case "$mode" in
    prepared)
        entries=(
            train/manifest.json
            train/random.jsonl
            train/hard.jsonl
            train/mixed.jsonl
            dev/manifest.json
            dev/instances.jsonl
        )
        ;;
    raw)
        entries=(
            raw/swebench/train.parquet
            raw/swebench/dev.parquet
            raw/swebench/manifest.json
            repos
        )
        ;;
    *)
        echo "Unknown mode: $mode (expected prepared or raw)" >&2
        exit 2
        ;;
esac

for entry in "${entries[@]}"; do
    if [[ ! -e "$source_dir/$entry" ]]; then
        echo "Missing required input: $source_dir/$entry" >&2
        exit 1
    fi
done
if [[ "$mode" == raw && ! -d "$source_dir/repos" ]]; then
    echo "repos must be a directory." >&2
    exit 1
fi

# Write beside the destination so incomplete archives never appear as output.
temporary=$(mktemp "$output_dir/.colab-data.XXXXXXXX.tar.gz")
trap 'rm -f -- "$temporary"' EXIT
tar -czf "$temporary" -C "$source_dir" -- "${entries[@]}"
# A hard link publishes without replacing a concurrently created destination.
ln -- "$temporary" "$output"
echo "Archive created: $output"
du -h -- "$output"
echo "List contents: tar -tzf \"$output\""
