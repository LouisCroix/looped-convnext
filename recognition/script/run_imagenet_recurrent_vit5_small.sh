#!/usr/bin/env bash
#SBATCH --job-name=vit5-small-recurrent
#SBATCH --gres=gpu:4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=3-00:00:00
#SBATCH --signal=B:USR1@1800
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
DATA_ROOT="${DATA_ROOT:-data/imagenet}"
MODEL_SIZE="${MODEL_SIZE:-small}"
RECIPE="${RECIPE:-bvit}"
ARCHITECTURE="${ARCHITECTURE:-vit5}"
DEPTH="${DEPTH:-6}"
REPEATS="${REPEATS:-5}"
ITERMODE="${ITERMODE:-blockwise}"
MIDLOOP="${MIDLOOP:-0}"
GPUS_PER_NODE="${GPUS_PER_NODE:-4}"
BS_PER_GPU="${BS_PER_GPU:-512}"
DRY_RUN="${DRY_RUN:-0}"
WANDB_MODE="${WANDB_MODE:-online}"
for key in DEPTH REPEATS GPUS_PER_NODE BS_PER_GPU; do
    if ! [[ "${!key}" =~ ^[1-9][0-9]*$ ]]; then
        echo "${key} must be a positive integer" >&2; exit 1
    fi
done
cd "${PROJECT_ROOT}"
[[ -x "${PYTHON_BIN}" ]] || { echo "Missing Python: ${PYTHON_BIN}" >&2; exit 1; }
[[ -d "${DATA_ROOT}/train" && -d "${DATA_ROOT}/val" ]] || { echo "Missing train/val under ${DATA_ROOT}" >&2; exit 1; }
[[ -z "${RESUME:-}" || -f "${RESUME}" ]] || { echo "Missing resume checkpoint: ${RESUME}" >&2; exit 1; }
ARGS=(--recipe "${RECIPE}" --depth "${DEPTH}" --repeats "${REPEATS}" --itermode "${ITERMODE}" --midloop "${MIDLOOP}"
    --data-root "${DATA_ROOT}" --batch-size "${BS_PER_GPU}" --wandb-mode "${WANDB_MODE}")
# Python supplies all recipe defaults and names; forward only explicit overrides.
for key in MAX_GLOBAL_BATCH_SIZE EPOCHS WARMUP_EPOCHS LR MIN_LR WARMUP_LR IMAGE_SIZE \
    OPTIMIZER OPT_EPS WEIGHT_DECAY CLIP_GRAD DROP_PATH_RATE MIXUP CUTMIX SMOOTHING \
    COLOR_JITTER REPROB EMA_DECAY LOSS EVAL_CROP_RATIO AMP_DTYPE ATTENTION_BACKEND \
    WORKERS SEED SAVE_EVERY RESUME OUTPUT_DIR AA VALIDATION_BATCH_SIZE ARCHITECTURE MODEL_SIZE; do
    if [[ -n "${!key:-}" ]]; then
        option="${key,,}"
        ARGS+=("--${option//_/-}" "${!key}")
    fi
done
for key in THREE_AUGMENT REPEATED_AUG AMP GRAD_CHECKPOINTING WARMUP_PREFIX QKV_BIAS; do
    if [[ -n "${!key:-}" ]]; then
        if ! [[ "${!key}" =~ ^[01]$ ]]; then
            echo "${key} must be 0 or 1" >&2; exit 1
        fi
        option="${key,,}"
        if [[ "${!key}" == 1 ]]; then ARGS+=("--${option//_/-}"); else ARGS+=("--no-${option//_/-}"); fi
    fi
done
ARGS+=("$@")
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export PYTHONUNBUFFERED=1
# Print resolved settings before CUDA initialization; no writes or downloads.
WORLD_SIZE="${GPUS_PER_NODE}" "${PYTHON_BIN}" recognition/imagenet_recurrent_vit5_small.py "${ARGS[@]}" --print-config
COMMAND=("${PYTHON_BIN}" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="${GPUS_PER_NODE}"
    recognition/imagenet_recurrent_vit5_small.py "${ARGS[@]}")
if [[ "${DRY_RUN}" == 1 ]]; then
    printf '%q ' "${COMMAND[@]}"
    printf '\n'
    exit 0
fi
"${PYTHON_BIN}" -c 'import sys, torch; n=int(sys.argv[1]); assert torch.cuda.is_available() and torch.cuda.device_count() >= n, "CUDA preflight failed"' "${GPUS_PER_NODE}"
mkdir -p logs
# Signal workers directly rather than terminating the elastic launcher.
TRAIN_PID=""
trap 'if [[ -n "${TRAIN_PID}" ]]; then pkill -USR1 -P "${TRAIN_PID}" || true; fi' USR1 TERM
"${COMMAND[@]}" &
TRAIN_PID=$!
STATUS=0
while true; do
    wait "${TRAIN_PID}" && STATUS=0 || STATUS=$?
    if ! kill -0 "${TRAIN_PID}" 2>/dev/null; then break; fi
done
exit "${STATUS}"
