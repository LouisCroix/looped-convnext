#!/usr/bin/env bash
#SBATCH --job-name=convnext-dino-300
#SBATCH --gres=gpu:4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=3-00:00:00
#SBATCH --signal=B:USR1@600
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
GPUS_PER_NODE="${GPUS_PER_NODE:-4}"

# Main configurable parameters: edit these defaults or set matching environment variables before submission.
# Empty Auto values use Python's resolved model recipe; assign a value to override it.
# BS_PER_GPU is estimated from the active model, loops, views, precision, and GPU memory budget.
# Precedence: appended CLI arguments > environment variables > defaults below.
# Data and run mode (OUTPUT_DIR is the root; the trainer appends run identifiers).
DATA_ROOT="${DATA_ROOT:-data/imagenet}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs}"
RESUME="${RESUME:-}"
CHECKPOINT="${CHECKPOINT:-}"           # Only used with EVAL_ONLY=1
EVAL_ONLY="${EVAL_ONLY:-0}"
SMOKE_TEST="${SMOKE_TEST:-0}"           # 1: Python overrides settings with a small model and dataset configuration
DRY_RUN="${DRY_RUN:-0}"
REQUIRE_CUDA="${REQUIRE_CUDA:-1}"
COMPILE="${COMPILE:-}"                 # Empty: torch.compile for ConvNeXt on GPUs if it can be set up; 1: --compile; 0: --no-compile, the original code

# Backbone selection; ConvNeXt-specific settings below are ignored for ViT.
MODEL_TYPE="${MODEL_TYPE:-vit}"       # conv / vit
VIT_MODEL="${VIT_MODEL:-t}"           # t=ViT-5 Tiny/16; s=ViT-5 Small/16
VIT_DEPTH="${VIT_DEPTH:-8}"
VIT_REPEATS="${VIT_REPEATS:-6}"
MIDLOOP="${MIDLOOP:-0}"               # 1: first/last blocks once; repeat only middle blocks
ITERMODE="${ITERMODE:-blockwise}"     # blockwise / layerwise
ATTENTION_BACKEND="${ATTENTION_BACKEND:-sdpa}" # sdpa / eager
GRAD_CHECKPOINTING="${GRAD_CHECKPOINTING:-0}"

# Looped ConvNeXt architecture: ARR1 sets unique blocks per stage; ARR2 sets weight-sharing repetitions.
V="${V:-2}"                           # 1 / 2
CONV_MODEL="${CONV_MODEL:-a}"           # t=Tiny; a=Atto; n=Nano (a/n: V2 only)
ARR1="${ARR1:-}" # Auto: 2,2,6,2 / Nano: 2,2,8,2
ARR2="${ARR2:-}" # Auto: 6,6,6,6
DROP_PATH_RATE="${DROP_PATH_RATE:-0.1}"

# Batches count source images; auto batch and accumulation preserve GLOBAL_BATCH_SIZE.
EPOCHS="${EPOCHS:-}" # Auto: 300 / Nano or ViT-S: 400
WARMUP_EPOCHS="${WARMUP_EPOCHS:-10}"
BS_PER_GPU="${BS_PER_GPU:-}" # Empty or 0: automatic A100 memory estimate; positive value: explicit override
GPU_MEMORY_GB="${GPU_MEMORY_GB:-80}" # Auto-batch budget: 80 for A100 80GB, 40 for A100 40GB
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-1024}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-0}" # 0: infer accumulation steps from the global batch size
BASE_LR="${BASE_LR:-}" # Auto: 0.0005 / Nano or ViT-S: 0.00075
REFERENCE_BATCH_SIZE="${REFERENCE_BATCH_SIZE:-256}" # Peak LR = BASE_LR * global batch size / reference batch size
MIN_LR="${MIN_LR:-}" # Auto: 1e-6 / Nano or ViT-S: 2e-6
WEIGHT_DECAY="${WEIGHT_DECAY:-0.04}"
WEIGHT_DECAY_END="${WEIGHT_DECAY_END:-0.4}"
BETA1="${BETA1:-0.9}"
BETA2="${BETA2:-0.999}"
ADAM_EPS="${ADAM_EPS:-1e-8}"
CLIP_GRAD="${CLIP_GRAD:-}" # Auto: 3.0 / Nano or ViT-S: 0.3
AMP_DTYPE="${AMP_DTYPE:-}" # Auto: float16 / Nano or ViT-S: bfloat16
WORKERS="${WORKERS:-}" # Auto: 8 / Nano or ViT-S: 10
SEED="${SEED:-0}"

# DINO teacher, temperatures, and projection head.
TEACHER_MOMENTUM="${TEACHER_MOMENTUM:-0.996}"
WARMUP_TEACHER_TEMP="${WARMUP_TEACHER_TEMP:-0.04}"
TEACHER_TEMP="${TEACHER_TEMP:-0.07}"
TEACHER_TEMP_WARMUP_EPOCHS="${TEACHER_TEMP_WARMUP_EPOCHS:-}" # Auto: 30 / Nano or ViT-S: 50
STUDENT_TEMP="${STUDENT_TEMP:-0.1}"
CENTER_MOMENTUM="${CENTER_MOMENTUM:-0.9}"
FREEZE_LAST_LAYER="${FREEZE_LAST_LAYER:-}" # Auto: 1 / Nano or ViT-S: 3
NORM_LAST_LAYER="${NORM_LAST_LAYER:-}" # Auto: 0 / Nano or ViT-S: 1 (freeze weight-norm scale)
HEAD_LAYERS="${HEAD_LAYERS:-3}"
HIDDEN_DIM="${HIDDEN_DIM:-2048}"
BOTTLENECK_DIM="${BOTTLENECK_DIM:-256}"
OUT_DIM="${OUT_DIM:-65536}"  # 65536

# Multi-crop augmentation: two global crops and configurable local crops; arrays accept commas or spaces.
GLOBAL_SIZE="${GLOBAL_SIZE:-224}"
LOCAL_SIZE="${LOCAL_SIZE:-96}"
LOCAL_CROPS="${LOCAL_CROPS:-}" # Auto: 8 / Nano or ViT-S: 10
GLOBAL_SCALE="${GLOBAL_SCALE:-}" # Auto: 0.4,1.0 / Nano or ViT-S: 0.25,1.0
LOCAL_SCALE="${LOCAL_SCALE:-}" # Auto: 0.05,0.4 / Nano or ViT-S: 0.05,0.25
COLOR_JITTER="${COLOR_JITTER:-0.4,0.4,0.2,0.1}"

# Optional kNN: 0 disables evaluation; positive values set the epoch interval. Sample limits of 0 use all data.
KNN_EVERY="${KNN_EVERY:-0}"
KNN_K="${KNN_K:-20}"
KNN_TEMPERATURE="${KNN_TEMPERATURE:-0.07}"
KNN_TRAIN_LIMIT="${KNN_TRAIN_LIMIT:-0}"
KNN_VAL_LIMIT="${KNN_VAL_LIMIT:-0}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-128}"
QUERY_CHUNK="${QUERY_CHUNK:-256}"
BANK_CHUNK="${BANK_CHUNK:-4096}"
LIMIT_TRAIN="${LIMIT_TRAIN:-0}"         # For small training checks; 0 uses all training samples

# Saving and W&B: empty project/name values are generated automatically; supplied values become prefixes.
SAVE_EVERY="${SAVE_EVERY:-20}"
LOG_EVERY="${LOG_EVERY:-50}"
WANDB_MODE="${WANDB_MODE:-online}"      # online / offline / disabled
WANDB_PROJECT="${WANDB_PROJECT:-}"
WANDB_NAME="${WANDB_NAME:-}"
WANDB_ENTITY="${WANDB_ENTITY:-}"

[[ "${GPUS_PER_NODE}" =~ ^[1-9][0-9]*$ ]] || { echo 'GPUS_PER_NODE must be positive' >&2; exit 1; }
cd "${PROJECT_ROOT}"
# Python resolves recipe and automatic batch defaults after all CLI overrides.
TRAIN_ARGS=(--defaults-profile shell)
PARAMETERS=(DATA_ROOT OUTPUT_DIR WANDB_PROJECT WANDB_NAME WANDB_ENTITY WANDB_MODE RESUME CHECKPOINT
    MODEL_TYPE VIT_MODEL VIT_DEPTH VIT_REPEATS MIDLOOP ITERMODE ATTENTION_BACKEND
    CONV_MODEL ARR1 ARR2 AMP_DTYPE EPOCHS WARMUP_EPOCHS GLOBAL_BATCH_SIZE GRAD_ACCUM_STEPS
    GPU_MEMORY_GB REFERENCE_BATCH_SIZE WORKERS SEED SAVE_EVERY LOG_EVERY HEAD_LAYERS HIDDEN_DIM BOTTLENECK_DIM OUT_DIM
    GLOBAL_SIZE LOCAL_SIZE LOCAL_CROPS TEACHER_TEMP_WARMUP_EPOCHS FREEZE_LAST_LAYER KNN_EVERY KNN_K
    KNN_TRAIN_LIMIT KNN_VAL_LIMIT QUERY_CHUNK BANK_CHUNK EVAL_BATCH_SIZE LIMIT_TRAIN BASE_LR MIN_LR
    WEIGHT_DECAY WEIGHT_DECAY_END BETA1 BETA2 ADAM_EPS TEACHER_MOMENTUM TEACHER_TEMP WARMUP_TEACHER_TEMP
    STUDENT_TEMP CENTER_MOMENTUM CLIP_GRAD DROP_PATH_RATE KNN_TEMPERATURE FLIP_PROB JITTER_PROB GRAY_PROB
    GLOBAL_BLUR1 GLOBAL_BLUR2 LOCAL_BLUR SOLARIZE_PROB)
for parameter in "${PARAMETERS[@]}"; do
    if [[ -n "${!parameter:-}" ]]; then
        flag="${parameter,,}"
        TRAIN_ARGS+=("--${flag//_/-}" "${!parameter}")
    fi
done
[[ -z "${V:-}" ]] || TRAIN_ARGS+=(--convnext-version "${V}")
[[ -z "${BS_PER_GPU:-}" ]] || TRAIN_ARGS+=(--batch-size "${BS_PER_GPU}")
for parameter in GLOBAL_SCALE LOCAL_SCALE COLOR_JITTER BLUR_SIGMA; do
    if [[ -n "${!parameter:-}" ]]; then
        flag="${parameter,,}"
        read -r -a values <<< "${!parameter//,/ }"
        TRAIN_ARGS+=("--${flag//_/-}" "${values[@]}")
    fi
done
for parameter in NORM_LAST_LAYER EVAL_ONLY SMOKE_TEST GRAD_CHECKPOINTING COMPILE; do
    if [[ -n "${!parameter:-}" ]]; then
        flag="${parameter,,}"
        flag="${flag//_/-}"
        case "${!parameter}" in
            1|true) TRAIN_ARGS+=("--${flag}");;
            0|false) TRAIN_ARGS+=("--no-${flag}");;
            *) echo "${parameter} must be 0/1 or false/true" >&2; exit 1;;
        esac
    fi
done
TRAIN_ARGS+=("$@")
COMMAND=("${PYTHON_BIN}" -m torch.distributed.run --standalone --nnodes=1
    --nproc_per_node="${GPUS_PER_NODE}" dino/imagenet_recurrent_cnn_dino.py "${TRAIN_ARGS[@]}")
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export PYTHONUNBUFFERED=1
if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf 'command='
    printf '%q ' "${COMMAND[@]}"
    printf '\n'
    WORLD_SIZE="${GPUS_PER_NODE}" "${PYTHON_BIN}" dino/imagenet_recurrent_cnn_dino.py "${TRAIN_ARGS[@]}" --dry-run
    exit 0
fi
GLIBC_VERSION="$(getconf GNU_LIBC_VERSION 2>/dev/null || true)"
GLIBC_VERSION="${GLIBC_VERSION#glibc }"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${XDG_CACHE_HOME:-${HOME}/.cache}/triton/${HOSTNAME:-unknown}-glibc${GLIBC_VERSION:-unknown}}"
mkdir -p logs "${TRITON_CACHE_DIR}"
if [[ "${REQUIRE_CUDA:-1}" == 1 ]]; then
    EXPECTED_GPUS="${GPUS_PER_NODE}" "${PYTHON_BIN}" -c 'import os, torch; n=int(os.environ["EXPECTED_GPUS"]); assert torch.cuda.is_available() and torch.cuda.device_count() >= n; [torch.empty(1,device=f"cuda:{i}") for i in range(n)]; print("CUDA preflight passed")'
fi
# torchrun propagates TERM to workers, whose handler preserves the latest completed epoch.
child=''
forward_stop() { [[ -z "${child}" ]] || kill -TERM "${child}" 2>/dev/null || true; }
trap forward_stop USR1 TERM INT
"${COMMAND[@]}" &
child=$!
set +e
wait "${child}"
status=$?
if kill -0 "${child}" 2>/dev/null; then
    wait "${child}"
    status=$?
fi
exit "${status}"
