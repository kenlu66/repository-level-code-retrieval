#!/usr/bin/env bash
# Run Hard and Random H3 test inference as two independent Slurm array tasks.
# Submit from the PACE project root:
#   sbatch scripts/pace_h3_inference.sbatch
# Task 0 evaluates Hard; task 1 evaluates Random.
#SBATCH --job-name=codebert-h3
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=nvidia-gpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-1
#SBATCH --output=codebert-h3-%A_%a.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this script from the project root}"

strategies=(hard random)
strategy=${strategies["${SLURM_ARRAY_TASK_ID:?Missing Slurm array task ID}"]}
checkpoint="$PWD/data/h3/checkpoints/$strategy"
instances="$PWD/data/h3/test/instances.jsonl"
manifest="$PWD/data/h3/test/manifest.json"
output="$PWD/results/codebert/h3/${strategy}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"

[[ -d .pace-codebert-deps ]] || {
    echo 'Missing .pace-codebert-deps' >&2
    exit 1
}
[[ -f "$checkpoint/reranker.json" ]] || {
    echo "Missing checkpoint: $checkpoint" >&2
    exit 1
}
[[ -f "$instances" && -f "$manifest" ]] || {
    echo 'Missing prepared H3 test data' >&2
    exit 1
}
[[ ! -e "$output" ]] || {
    echo "Output directory already exists: $output" >&2
    exit 1
}

module purge
module load llm-python-apis/2025.06.03
export PYTHONPATH="$PWD/.pace-codebert-deps:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

python - "$manifest" "$instances" "$checkpoint/reranker.json" "$strategy" <<'PY'
import json
import sys
from pathlib import Path

manifest_path, instances_path, checkpoint_path = map(Path, sys.argv[1:4])
strategy = sys.argv[4]
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
line_count = sum(1 for line in instances_path.open(encoding="utf-8") if line.strip())
if manifest.get("state") != "complete":
    raise SystemExit(f"H3 manifest is not complete: {manifest.get('state')}")
if manifest.get("failed") != 0 or manifest.get("retained") != line_count:
    raise SystemExit("H3 manifest counts do not match instances.jsonl")
saved_strategy = checkpoint.get("metadata", {}).get("provenance", {}).get("strategy")
if saved_strategy != strategy:
    raise SystemExit(f"Checkpoint strategy is {saved_strategy!r}, expected {strategy!r}")
print(f"Validated {line_count} H3 instances for {strategy}")
PY

mkdir -p "$PWD/results/codebert/h3"
echo "Host: $(hostname)"
echo "Strategy: $strategy"
echo "Checkpoint: $checkpoint"
echo "Instances: $instances"
echo "Output: $output"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

python scripts/evaluate_codebert.py \
    --checkpoint "$checkpoint" \
    --instances "$instances" \
    --split test \
    --output-dir "$output" \
    --device cuda \
    --batch-size 16 \
    --threads "${SLURM_CPUS_PER_TASK}"

echo "Completed H3 $strategy inference: $output"
