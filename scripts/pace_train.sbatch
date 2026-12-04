#!/usr/bin/env bash
# Listwise + Query-aware CodeBERT experiment for one sampling strategy.
# Submit from the project root after pace_setup.sbatch completes:
#   sbatch --job-name=codebert-listwise-random scripts/pace_train.sbatch random
#   sbatch --job-name=codebert-listwise-hard scripts/pace_train.sbatch hard
#   sbatch --job-name=codebert-listwise-mixed scripts/pace_train.sbatch mixed
# The generic GPU request plus nvidia-gpu constraint accepts the first available
# NVIDIA model while excluding AMD MI210/R9700, which need a ROCm environment.
#SBATCH --job-name=codebert-listwise
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=nvidia-gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this script from the project root}"

strategy=${1:-}
case "$strategy" in
    random|hard|mixed) ;;
    *) echo 'Usage: sbatch scripts/pace_train.sbatch random|hard|mixed' >&2; exit 2 ;;
esac
epochs=5
micro_batch=1
accumulation_steps=4
listwise_temperature=1.0
listwise_file_batch_size=4
learning_rate=2e-5
eval_batch_size=4

[[ -d .pace-codebert-deps ]] || {
    echo 'Run scripts/pace_setup.sbatch first' >&2
    exit 1
}
[[ -f "data/selected/train/${strategy}.jsonl" ]] || {
    echo "Missing data/selected/train/${strategy}.jsonl" >&2
    exit 1
}
[[ -f data/selected/dev/instances.jsonl ]] || {
    echo 'Missing data/selected/dev/instances.jsonl' >&2
    exit 1
}

module purge
module load llm-python-apis/2025.06.03
export PYTHONPATH="$PWD/.pace-codebert-deps:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

read -r issue_count pair_count positive_count negative_count min_list max_list \
    multi_positive updates_per_epoch < <(python - "$strategy" "$micro_batch" "$accumulation_steps" <<'PY'
import sys
from pathlib import Path

from experiments.codebert.data import load_training_pairs
from experiments.codebert.training import listwise_groups

strategy = sys.argv[1]
pairs, _ = load_training_pairs(Path('data/selected/train') / f'{strategy}.jsonl', strategy)
groups = listwise_groups(pairs)
sizes = [len(group) for group in groups]
positive_counts = [sum(pair['label'] == 1 for pair in group) for group in groups]
effective_issue_batch = int(sys.argv[2]) * int(sys.argv[3])
updates_per_epoch = (len(groups) + effective_issue_batch - 1) // effective_issue_batch
print(
    len(groups),
    len(pairs),
    sum(pair['label'] == 1 for pair in pairs),
    sum(pair['label'] == 0 for pair in pairs),
    min(sizes),
    max(sizes),
    sum(count > 1 for count in positive_counts),
    updates_per_epoch,
)
PY
)

echo "Objective: listwise | Strategy: ${strategy} | Truncation: query_aware"
echo "Issues: ${issue_count} | Pairs: ${pair_count} (${positive_count} positive, ${negative_count} negative)"
echo "List size: ${min_list}-${max_list} | Multi-positive issues: ${multi_positive}"
echo "Epochs: ${epochs} | Updates/epoch: ${updates_per_epoch} | Effective issue batch: $((micro_batch * accumulation_steps))"
echo "LR: ${learning_rate} | Temperature: ${listwise_temperature} | Encoder file chunk: ${listwise_file_batch_size}"

# Job IDs make this a fresh directory on the shared filesystem for every run.
output="$PWD/data/processed/codebert/${strategy}_listwise_query_aware_seed42_${SLURM_JOB_ID}"
[[ ! -e "$output" ]] || {
    echo "Output already exists: $output" >&2
    exit 1
}

python - <<'PY'
import torch

assert torch.cuda.is_available(), 'CUDA is unavailable'
assert torch.version.hip is None, 'This job expects the CUDA environment on an NVIDIA GPU'
print(
    'PyTorch:', torch.__version__,
    '| CUDA:', torch.version.cuda,
    '| GPU:', torch.cuda.get_device_name(0),
    '| bf16:', torch.cuda.is_bf16_supported(),
)
PY

python scripts/train_codebert.py \
    --train-pairs "$PWD/data/selected/train/${strategy}.jsonl" \
    --strategy "$strategy" \
    --dev-instances "$PWD/data/selected/dev/instances.jsonl" \
    --cache-dir "$PWD/data/cache/codebert/huggingface" \
    --output-dir "$output" \
    --device cuda \
    --precision fp32 \
    --seed 42 \
    --objective listwise \
    --listwise-temperature "$listwise_temperature" \
    --listwise-file-batch-size "$listwise_file_batch_size" \
    --truncation query_aware \
    --epochs "$epochs" \
    --batch-size "$micro_batch" \
    --accumulation-steps "$accumulation_steps" \
    --learning-rate "$learning_rate" \
    --eval-every "$updates_per_epoch" \
    --eval-batch-size "$eval_batch_size" \
    --threads "$SLURM_CPUS_PER_TASK"

echo "Training complete: $output"
