#!/usr/bin/env bash
#SBATCH --job-name=dino-knn-loop-eval
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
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
PYTHON_BIN="${PYTHON_BIN:-$(command -v python || command -v python3)}"
CHECKPOINT="${CHECKPOINT:-}"
SWEEP_MODE="${SWEEP_MODE:-stage3}"
DATA_ROOT="${DATA_ROOT:-data/imagenet}"
OUTPUT_DIR="${OUTPUT_DIR:-}"
GPUS_PER_NODE="${GPUS_PER_NODE:-1}"
BS_PER_GPU="${BS_PER_GPU:-256}"
WORKERS="${WORKERS:-4}"
AMP="${AMP:-0}"
AMP_DTYPE="${AMP_DTYPE:-bfloat16}"
KNN_TRAIN_LIMIT="${KNN_TRAIN_LIMIT:-${LIMIT_TRAIN:-0}}"
KNN_VAL_LIMIT="${KNN_VAL_LIMIT:-${LIMIT_VAL:-0}}"
KNN_K="${KNN_K:-20}"
KNN_TEMPERATURE="${KNN_TEMPERATURE:-0.07}"
QUERY_CHUNK="${QUERY_CHUNK:-256}"
BANK_CHUNK="${BANK_CHUNK:-16384}"
OVERWRITE="${OVERWRITE:-0}"
COMPILE="${COMPILE:-}"  # empty: torch.compile for ConvNeXt on GPUs if it can be set up; 1: --compile; 0: --no-compile, the original code
DRY_RUN="${DRY_RUN:-0}"

cd "${PROJECT_ROOT}"

if [[ "${SWEEP_MODE}" != "stage3" && "${SWEEP_MODE}" != "all" && "${SWEEP_MODE}" != "vit" ]]; then
    echo "SWEEP_MODE must be stage3, all or vit, got ${SWEEP_MODE}" >&2
    exit 1
fi

if [[ -z "${CHECKPOINT}" ]]; then
    echo "CHECKPOINT must point to a DINO checkpoint or exported teacher backbone" >&2
    exit 1
fi
if [[ ! -f "${CHECKPOINT}" ]]; then
    echo "Checkpoint not found: ${CHECKPOINT}" >&2
    exit 1
fi
if [[ ! -d "${DATA_ROOT}/train" || ! -d "${DATA_ROOT}/val" ]]; then
    echo "Expected ImageNet train and val directories under ${DATA_ROOT}" >&2
    exit 1
fi
if [[ ! -x "${PYTHON_BIN}" ]]; then
    echo "Python executable not found: ${PYTHON_BIN}" >&2
    exit 1
fi
if ! [[ "${GPUS_PER_NODE}" =~ ^[1-9][0-9]*$ ]]; then
    echo "GPUS_PER_NODE must be a positive integer, got ${GPUS_PER_NODE}" >&2
    exit 1
fi
if ! [[ "${BS_PER_GPU}" =~ ^[1-9][0-9]*$ ]]; then
    echo "BS_PER_GPU must be a positive integer, got ${BS_PER_GPU}" >&2
    exit 1
fi
if ! [[ "${WORKERS}" =~ ^[0-9]+$ && "${KNN_TRAIN_LIMIT}" =~ ^[0-9]+$ && "${KNN_VAL_LIMIT}" =~ ^[0-9]+$ ]]; then
    echo "WORKERS and kNN sample limits must be non-negative integers" >&2
    exit 1
fi
if [[ "${AMP}" != "0" && "${AMP}" != "1" ]]; then
    echo "AMP must be 0 or 1, got ${AMP}" >&2
    exit 1
fi
if [[ "${AMP_DTYPE}" != "bfloat16" && "${AMP_DTYPE}" != "float16" ]]; then
    echo "AMP_DTYPE must be bfloat16 or float16, got ${AMP_DTYPE}" >&2
    exit 1
fi
if [[ "${OVERWRITE}" != "0" && "${OVERWRITE}" != "1" ]]; then
    echo "OVERWRITE must be 0 or 1, got ${OVERWRITE}" >&2
    exit 1
fi
if [[ -n "${COMPILE}" && "${COMPILE}" != "0" && "${COMPILE}" != "1" ]]; then
    echo "COMPILE must be 0 or 1, got ${COMPILE}" >&2
    exit 1
fi
if [[ "${DRY_RUN}" != "0" && "${DRY_RUN}" != "1" ]]; then
    echo "DRY_RUN must be 0 or 1, got ${DRY_RUN}" >&2
    exit 1
fi

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export TORCH_NCCL_TRACE_BUFFER_SIZE="${TORCH_NCCL_TRACE_BUFFER_SIZE:-2000}"
export TORCH_NCCL_DUMP_ON_TIMEOUT="${TORCH_NCCL_DUMP_ON_TIMEOUT:-1}"

EVAL_ARGS=(
    --checkpoint "${CHECKPOINT}"
    --sweep-mode "${SWEEP_MODE}"
    --data-root "${DATA_ROOT}"
    --batch-size "${BS_PER_GPU}"
    --workers "${WORKERS}"
    --knn-train-limit "${KNN_TRAIN_LIMIT}"
    --knn-val-limit "${KNN_VAL_LIMIT}"
    --knn-k "${KNN_K}"
    --knn-temperature "${KNN_TEMPERATURE}"
    --query-chunk "${QUERY_CHUNK}"
    --bank-chunk "${BANK_CHUNK}"
    --device cuda
    --amp-dtype "${AMP_DTYPE}"
)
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
if [[ "${COMPILE}" == "1" ]]; then
    EVAL_ARGS+=(--compile)
elif [[ "${COMPILE}" == "0" ]]; then
    EVAL_ARGS+=(--no-compile)
fi

COMMAND=("${PYTHON_BIN}" -m torch.distributed.run --standalone
    --nproc-per-node "${GPUS_PER_NODE}" dino/imagenet_recurrent_cnn_dino_loop_eval.py
    "${EVAL_ARGS[@]}" "$@")
if [[ "${DRY_RUN}" == "1" ]]; then
    printf '%q ' "${COMMAND[@]}"
    printf '\n'
else
    exec "${COMMAND[@]}"
fi
