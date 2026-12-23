#!/usr/bin/env bash
#SBATCH --job-name=convnext-dino-linear
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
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
GPUS_PER_NODE="${GPUS_PER_NODE:-1}"
DATA_ROOT="${DATA_ROOT:-data/imagenet}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/dino_linear}"
CHECKPOINT="${CHECKPOINT:-}"
RESUME="${RESUME:-}"
LR_GRID="${LR_GRID:-0.0001,0.0003,0.001,0.003,0.01,0.03,0.1}"
[[ "${GPUS_PER_NODE}" =~ ^[1-9][0-9]*$ ]] || { echo 'GPUS_PER_NODE must be positive' >&2; exit 1; }
read -r -a rates <<< "${LR_GRID//,/ }"
ARGS=(--data-root "${DATA_ROOT}" --output-dir "${OUTPUT_DIR}" --epochs "${EPOCHS:-100}"
    --batch-size "${BS_PER_GPU:-128}" --global-batch-size "${GLOBAL_BATCH_SIZE:-1024}"
    --workers "${WORKERS:-8}" --amp-dtype "${AMP_DTYPE:-float32}" --seed "${SEED:-0}"
    --wandb-mode "${WANDB_MODE:-disabled}" --wandb-entity "${WANDB_ENTITY:-}" --lr-grid "${rates[@]}")
[[ -z "${CHECKPOINT}" ]] || ARGS+=(--checkpoint "${CHECKPOINT}")
[[ -z "${RESUME}" ]] || ARGS+=(--resume "${RESUME}")
[[ "${LOOP_WEIGHTED:-0}" != 1 ]] || ARGS+=(--loop-weighted)
[[ "${EVAL_ONLY:-0}" != 1 ]] || ARGS+=(--eval-only)
[[ "${SMOKE_TEST:-0}" != 1 ]] || ARGS+=(--smoke-test)
ARGS+=("$@")
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export PYTHONUNBUFFERED=1
COMMAND=("${PYTHON_BIN}" -m torch.distributed.run --standalone --nnodes=1
    --nproc_per_node="${GPUS_PER_NODE}" dino/imagenet_recurrent_cnn_dino_linear.py "${ARGS[@]}")
if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf '%q ' "${COMMAND[@]}"
    printf '\n'
    exit 0
fi
# torchrun validates device availability; requested GPUs must match GPUS_PER_NODE.
exec "${COMMAND[@]}"
