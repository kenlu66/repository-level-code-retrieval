#!/usr/bin/env bash
# Submit from the project root: sbatch scripts/pace_setup.sbatch
#SBATCH --job-name=codebert-setup
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=codebert-setup-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this script from the project root}"
[[ -f scripts/download_codebert.py ]] || { echo 'Wrong project directory' >&2; exit 1; }
module purge
module load llm-python-apis/2025.06.03

# Install only the missing packages into shared storage, preserving module packages.
deps="$PWD/.pace-codebert-deps"
temporary=$(mktemp -d "$PWD/.pace-codebert-deps.XXXXXXXX")
trap 'rm -rf -- "$temporary"' EXIT
if [[ ! -d "$deps" ]]; then
    python -m pip install --no-deps --target "$temporary" \
        'pyarrow==22.0.0' 'rank-bm25==0.2.2' 'unidiff==1.0.1'
    mv -T -- "$temporary" "$deps"
fi
export PYTHONPATH="$deps:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

python - <<'PY'
from pathlib import Path
from experiments.codebert.data import load_prepared, load_training_pairs

root = Path('data/selected')
dev, _ = load_prepared(root / 'dev/instances.jsonl', expected_split='dev')
for strategy in ('random', 'hard', 'mixed'):
    pairs, ids = load_training_pairs(root / 'train' / f'{strategy}.jsonl', strategy)
    assert not ids.intersection(item.instance_id for item in dev)
    print(strategy, len(ids), 'issues;', len(pairs), 'pairs;', len(dev), 'dev issues')
PY

python scripts/download_codebert.py --cache-dir "$PWD/data/cache/codebert/huggingface"
python -m pip list > pace-environment.txt
echo 'Setup complete. Submit scripts/pace_train.sbatch next.'
