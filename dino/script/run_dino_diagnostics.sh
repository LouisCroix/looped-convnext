#!/usr/bin/env bash
#SBATCH --job-name=dino-diagnostics
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -d "${SCRIPT_DIR}/../../dino/script" ]]; then
    PROJECT_ROOT="${PROJECT_ROOT:-$(cd -- "${SCRIPT_DIR}/../.." && pwd)}"
else
    # Slurm executes a spooled copy outside the repository.
    PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
fi
cd "${PROJECT_ROOT}"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python || command -v python3)}"
RUN_DIR="${RUN_DIR:-outputs/dino_convnext}"
DATA_ROOT="${DATA_ROOT:-data/imagenet}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/dino_diagnostics/${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)}}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTHONUNBUFFERED=1
# One GPU evaluates checkpoints sequentially; it does not join or modify training.
COMMAND=("${PYTHON_BIN}" dino/diagnose_dino.py --run-dir "${RUN_DIR}" --data-root "${DATA_ROOT}" \
    --output-dir "${OUTPUT_DIR}" --epoch-every "${EPOCH_EVERY:-20}" --device cuda \
    --model-type "${MODEL_TYPE:-auto}" \
    --amp-dtype "${AMP_DTYPE:-float32}" --batch-size "${BATCH_SIZE:-64}" \
    --workers "${WORKERS:-8}" --train-per-class "${TRAIN_PER_CLASS:-50}" \
    --val-per-class "${VAL_PER_CLASS:-10}" --seed "${SEED:-0}" "$@")
if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf '%q ' "${COMMAND[@]}"
    printf '\n'
    exit 0
fi
exec "${COMMAND[@]}"
