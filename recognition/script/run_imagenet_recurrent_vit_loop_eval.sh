#!/usr/bin/env bash
#SBATCH --job-name=vit-loop-eval
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -d "${SCRIPT_DIR}/../../recognition/script" ]]; then
    PROJECT_ROOT="${PROJECT_ROOT:-$(cd -- "${SCRIPT_DIR}/../.." && pwd)}"
else
    # Slurm executes a spooled copy outside the repository.
    PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
fi
PYTHON_BIN="${PYTHON_BIN:-$(command -v python || command -v python3)}"
CHECKPOINT="${CHECKPOINT:-}"
DATA_ROOT="${DATA_ROOT:-}"
OUTPUT_DIR="${OUTPUT_DIR:-}"
GPUS_PER_NODE="${GPUS_PER_NODE:-1}"
BS_PER_GPU="${BS_PER_GPU:-128}"
WORKERS="${WORKERS:-8}"
WEIGHTS="${WEIGHTS:-raw}"
AMP="${AMP:-1}"
AMP_DTYPE="${AMP_DTYPE:-bfloat16}"
LIMIT_VAL="${LIMIT_VAL:-0}"
OVERWRITE="${OVERWRITE:-0}"
DRY_RUN="${DRY_RUN:-0}"

cd "${PROJECT_ROOT}"
if [[ -z "${CHECKPOINT}" || ! -f "${CHECKPOINT}" ]]; then
    echo "CHECKPOINT must point to an existing classified Loop ViT checkpoint" >&2
    exit 1
fi
if [[ -n "${DATA_ROOT}" && ! -d "${DATA_ROOT}/val" ]]; then
    echo "ImageNet validation directory not found: ${DATA_ROOT}/val" >&2
    exit 1
fi
if [[ ! -x "${PYTHON_BIN}" ]]; then
    echo "Python executable not found: ${PYTHON_BIN}" >&2
    exit 1
fi
if [[ ! "${GPUS_PER_NODE}" =~ ^[1-9][0-9]*$ || ! "${BS_PER_GPU}" =~ ^[1-9][0-9]*$ ]]; then
    echo "GPUS_PER_NODE and BS_PER_GPU must be positive integers" >&2
    exit 1
fi
if [[ ! "${WORKERS}" =~ ^[0-9]+$ || ! "${LIMIT_VAL}" =~ ^[0-9]+$ ]]; then
    echo "WORKERS and LIMIT_VAL must be non-negative integers" >&2
    exit 1
fi
if [[ "${WEIGHTS}" != "raw" && "${WEIGHTS}" != "ema" ]]; then
    echo "WEIGHTS must be raw or ema" >&2
    exit 1
fi
if [[ "${AMP_DTYPE}" != "bfloat16" && "${AMP_DTYPE}" != "float16" ]]; then
    echo "AMP_DTYPE must be bfloat16 or float16" >&2
    exit 1
fi
if [[ ! "${AMP}" =~ ^[01]$ || ! "${OVERWRITE}" =~ ^[01]$ || ! "${DRY_RUN}" =~ ^[01]$ ]]; then
    echo "AMP, OVERWRITE and DRY_RUN must be 0 or 1" >&2
    exit 1
fi

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export TORCH_NCCL_TRACE_BUFFER_SIZE="${TORCH_NCCL_TRACE_BUFFER_SIZE:-2000}"
export TORCH_NCCL_DUMP_ON_TIMEOUT="${TORCH_NCCL_DUMP_ON_TIMEOUT:-1}"

EVAL_ARGS=(
    --checkpoint "${CHECKPOINT}"
    --weights "${WEIGHTS}"
    --batch-size "${BS_PER_GPU}"
    --workers "${WORKERS}"
    --limit-val "${LIMIT_VAL}"
    --device cuda
    --dist-backend nccl
    --amp-dtype "${AMP_DTYPE}"
)
if [[ -n "${DATA_ROOT}" ]]; then
    EVAL_ARGS+=(--data-root "${DATA_ROOT}")
fi
if [[ -n "${OUTPUT_DIR}" ]]; then
    EVAL_ARGS+=(--output-dir "${OUTPUT_DIR}")
fi
if [[ "${AMP}" == "1" ]]; then
    EVAL_ARGS+=(--amp)
else
    EVAL_ARGS+=(--no-amp)
fi
if [[ "${OVERWRITE}" == "1" ]]; then
    EVAL_ARGS+=(--overwrite)
fi

COMMAND=("${PYTHON_BIN}" -m torch.distributed.run --standalone
    --nproc-per-node "${GPUS_PER_NODE}" recognition/imagenet_recurrent_vit_loop_eval.py
    "${EVAL_ARGS[@]}" "$@")
if [[ "${DRY_RUN}" == "1" ]]; then
    printf '%q ' "${COMMAND[@]}"
    printf '\n'
else
    exec "${COMMAND[@]}"
fi
