#!/usr/bin/env bash
# Run on the source-data server, not PACE. Replaces data/selected completely.
# Pass --resume to keep completed records instead of replacing data/selected.
# No uploads or model training. Do not run while another process uses this data.
set -euo pipefail
resume=()
case "${1:-}" in
    --resume) resume=(--resume) ;;
    '') ;;
    *) echo 'Usage: bash scripts/prepare_selected_1000.sh [--resume]' >&2; exit 2 ;;
esac
[[ $# -le 1 ]] || exit 2

project_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project_root"
subset="$project_root/data/subsets/train1000_dev100_seed42"
output="$project_root/data/selected"
repos=${REPO_DIR:-/workspace/data/swebench/repos}
cache="$project_root/data/cache/codebert/summaries"

for file in train.parquet dev.parquet selection.json; do
    [[ -f "$subset/$file" ]] || { echo "Missing: $subset/$file" >&2; exit 1; }
done
[[ -d "$repos" ]] || { echo "Missing repository directory: $repos" >&2; exit 1; }
if [[ ${#resume[@]} -eq 0 ]]; then
    echo "Replacing prepared data: $output"
    rm -rf -- "$output"
elif [[ -f "$output/selection.json" ]]; then
    cmp -s "$subset/selection.json" "$output/selection.json" || {
        echo 'Selection changed; refusing to resume.' >&2; exit 1;
    }
fi
mkdir -p "$output"
cp -- "$subset/selection.json" "$output/selection.json"

uv run --no-sync python scripts/prepare_codebert.py \
    --data-dir "$subset" --repo-dir "$repos" --cache-dir "$cache" \
    --output-dir "$output/train" --limit 1000 --seed 42 "${resume[@]}"

uv run --no-sync python scripts/prepare_codebert_eval.py \
    --split dev --data-dir "$subset" --repo-dir "$repos" \
    --cache-dir "$cache" --output-dir "$output/dev" --limit 100 "${resume[@]}"

uv run --no-sync python - <<'PY'
import json
from pathlib import Path

root = Path('data/selected')
for split in ('train', 'dev'):
    manifest = json.loads((root / split / 'manifest.json').read_text())
    print(f'\n{split}:')
    for key in ('retained', 'failed', 'excluded_no_eligible_gold',
                'excluded_insufficient_negatives',
                'positive_pairs_per_condition', 'negative_pairs_per_condition'):
        if key in manifest:
            print(f'  {key}: {manifest[key]}')
print('\nPrepared data:', root.resolve())
PY
