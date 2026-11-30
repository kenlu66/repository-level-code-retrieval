#!/usr/bin/env bash
# Submit from the project root, after setup completes:
#   sbatch scripts/pace_train.sbatch random
#   sbatch scripts/pace_train.sbatch hard
#   sbatch scripts/pace_train.sbatch mixed
#SBATCH --job-name=codebert-train
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:rtx_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=codebert-train-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this script from the project root}"
strategy=${1:-random}
case "$strategy" in
    random|hard|mixed) ;;
    *) echo 'Strategy must be random, hard, or mixed' >&2; exit 2 ;;
esac
[[ -d .pace-codebert-deps ]] || { echo 'Run pace_setup.sbatch first' >&2; exit 1; }
module purge
module load llm-python-apis/2025.06.03
export PYTHONPATH="$PWD/.pace-codebert-deps:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

read -r updates_per_epoch updates pair_count < <(python - "$strategy" <<'PY'
import sys
from pathlib import Path
from experiments.codebert.data import load_training_pairs

strategy = sys.argv[1]
pairs, _ = load_training_pairs(Path('data/selected/train') / f'{strategy}.jsonl', strategy)
effective_batch = 16  # microbatch 16 x accumulation 1
print((len(pairs) + effective_batch - 1) // effective_batch,
      (len(pairs) * 10 + effective_batch - 1) // effective_batch,
      len(pairs))
PY
)
echo "Strategy: $strategy | About 10 epochs | Pairs: $pair_count | Updates: $updates | Eval every: $updates_per_epoch | LR: 1e-4 | Batch: 16"

# A fresh shared output directory per job; survives release of compute nodes.
output="$PWD/data/processed/codebert/selected_${strategy}_42_${SLURM_JOB_ID}"
python - <<'PY'
import torch
assert torch.cuda.is_available(), 'CUDA is unavailable'
print('PyTorch:', torch.__version__, 'GPU:', torch.cuda.get_device_name(0))
PY

python scripts/train_codebert.py \
    --train-pairs "$PWD/data/selected/train/${strategy}.jsonl" \
    --strategy "$strategy" \
    --dev-instances "$PWD/data/selected/dev/instances.jsonl" \
    --cache-dir "$PWD/data/cache/codebert/huggingface" \
    --output-dir "$output" \
    --device cuda --precision fp32 --seed 42 \
    --batch-size 16 --accumulation-steps 1 --learning-rate 1e-4 \
    --updates "$updates" --eval-every "$updates_per_epoch" --threads "$SLURM_CPUS_PER_TASK"
echo "Training complete: $output"
