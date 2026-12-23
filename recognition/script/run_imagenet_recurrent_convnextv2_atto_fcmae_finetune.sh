#!/usr/bin/env bash
#SBATCH --job-name=atto-fcmae-ft
#SBATCH --gres=gpu:4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=3-00:00:00
#SBATCH --signal=B:USR1@600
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
MODEL_VARIANT="${MODEL_VARIANT:-atto}"
DEFAULT_EPOCHS=600
DEFAULT_WARMUP=0
DEFAULT_BASE_LR=2e-4
DEFAULT_LAYER_DECAY=0.9
DEFAULT_LAYER_DECAY_TYPE=single
DEFAULT_SMOOTHING=0.2
# Variant defaults: paper Tables 9-11 and Meta TRAINING.md (Base/Large LR).
case "${MODEL_VARIANT}" in
    atto) DEFAULT_WEIGHT_DECAY=0.3; DEFAULT_DROP_PATH=0.1; DEFAULT_MIX=0.0 ;;
    femto) DEFAULT_WEIGHT_DECAY=0.05; DEFAULT_DROP_PATH=0.0; DEFAULT_MIX=0.3 ;;
    nano) DEFAULT_WEIGHT_DECAY=0.3; DEFAULT_DROP_PATH=0.1; DEFAULT_MIX=0.5 ;;
    tiny|base|large)
        DEFAULT_WEIGHT_DECAY=0.05; DEFAULT_MIX=0.8; DEFAULT_SMOOTHING=0.1
        if [[ "${MODEL_VARIANT}" == tiny ]]; then
            DEFAULT_EPOCHS=300; DEFAULT_WARMUP=40; DEFAULT_BASE_LR=8e-4; DEFAULT_DROP_PATH=0.2
        else
            DEFAULT_EPOCHS=100; DEFAULT_WARMUP=20; DEFAULT_BASE_LR=6.25e-4
            DEFAULT_LAYER_DECAY=0.6; DEFAULT_LAYER_DECAY_TYPE=group; DEFAULT_DROP_PATH=0.1
            [[ "${MODEL_VARIANT}" != large ]] || DEFAULT_DROP_PATH=0.2
        fi
        ;;
    *) echo "MODEL_VARIANT must be atto, femto, nano, tiny, base or large" >&2; exit 1 ;;
esac
STAGE_REPEATS="${STAGE_REPEATS:-2,2,2,2}"
GPUS_PER_NODE="${GPUS_PER_NODE:-4}"
BS_PER_GPU="${BS_PER_GPU:-256}"
MAX_GLOBAL_BATCH_SIZE="${MAX_GLOBAL_BATCH_SIZE:-1024}"
WORKERS="${WORKERS:-8}"
EPOCHS="${EPOCHS:-${DEFAULT_EPOCHS}}"
WARMUP_EPOCHS="${WARMUP_EPOCHS:-${DEFAULT_WARMUP}}"
BASE_LR="${BASE_LR:-${DEFAULT_BASE_LR}}"
REFERENCE_BATCH_SIZE="${REFERENCE_BATCH_SIZE:-256}"
MIN_LR="${MIN_LR:-1e-6}"
LAYER_DECAY="${LAYER_DECAY:-${DEFAULT_LAYER_DECAY}}"
LAYER_DECAY_TYPE="${LAYER_DECAY_TYPE:-${DEFAULT_LAYER_DECAY_TYPE}}"
WEIGHT_DECAY="${WEIGHT_DECAY:-${DEFAULT_WEIGHT_DECAY}}"
DROP_PATH_RATE="${DROP_PATH_RATE:-${DEFAULT_DROP_PATH}}"
REPROB="${REPROB:-0.25}"
MIXUP="${MIXUP:-${DEFAULT_MIX}}"
CUTMIX="${CUTMIX:-$(case "${MODEL_VARIANT}" in tiny|base|large) echo 1.0;; *) echo "${DEFAULT_MIX}";; esac)}"
SMOOTHING="${SMOOTHING:-${DEFAULT_SMOOTHING}}"
AA="${AA:-rand-m9-mstd0.5-inc1}"
EMA_DECAY="${EMA_DECAY:-0.9999}"
AMP_DTYPE="${AMP_DTYPE:-bfloat16}"
SEED="${SEED:-0}"
SAVE_EVERY="${SAVE_EVERY:-25}"
PRETRAINED_CHECKPOINT="${PRETRAINED_CHECKPOINT:-}"
RESUME="${RESUME:-}"
HF_HOME="${HF_HOME:-${PROJECT_ROOT}/.cache/huggingface}"
HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"
WANDB_MODE="${WANDB_MODE:-online}"
WANDB_PROJECT="${WANDB_PROJECT:-}"
WANDB_ENTITY="${WANDB_ENTITY:-}"
WANDB_NAME="${WANDB_NAME:-}"
WANDB_GROUP="${WANDB_GROUP:-}"
WANDB_DIR="${WANDB_DIR:-wandb/convnextv2-${MODEL_VARIANT}-fcmae}"
DRY_RUN="${DRY_RUN:-0}"
REQUIRE_CUDA="${REQUIRE_CUDA:-1}"

if [[ ! "${STAGE_REPEATS}" =~ ^[1-9][0-9]*(,[1-9][0-9]*){3}$ ]]; then
    echo "STAGE_REPEATS must contain exactly four comma-separated positive integers" >&2
    exit 1
fi
for value_name in GPUS_PER_NODE BS_PER_GPU MAX_GLOBAL_BATCH_SIZE EPOCHS REFERENCE_BATCH_SIZE; do
    value="${!value_name}"
    if ! [[ "${value}" =~ ^[1-9][0-9]*$ ]]; then
        echo "${value_name} must be a positive integer, got ${value}" >&2
        exit 1
    fi
done
if ! [[ "${WARMUP_EPOCHS}" =~ ^[0-9]+$ ]] || (( 10#${WARMUP_EPOCHS} > 10#${EPOCHS} )); then
    echo "WARMUP_EPOCHS must be an integer in [0, EPOCHS]" >&2
    exit 1
fi
if [[ ! -x "${PYTHON_BIN}" ]]; then
    echo "Python executable not found: ${PYTHON_BIN}" >&2
    exit 1
fi
if [[ ! -d "${DATA_ROOT}" ]]; then
    echo "ImageNet directory not found: ${DATA_ROOT}" >&2
    exit 1
fi
if [[ -n "${PRETRAINED_CHECKPOINT}" && ! -f "${PRETRAINED_CHECKPOINT}" ]]; then
    echo "Pretrained checkpoint not found: ${PRETRAINED_CHECKPOINT}" >&2
    exit 1
fi
if [[ -n "${RESUME}" && ! -f "${RESUME}" ]]; then
    echo "Resume checkpoint not found: ${RESUME}" >&2
    exit 1
fi
if [[ -n "${RESUME}" && -n "${PRETRAINED_CHECKPOINT}" ]]; then
    echo "RESUME and PRETRAINED_CHECKPOINT are mutually exclusive" >&2
    exit 1
fi

MICRO_GLOBAL_BATCH_SIZE=$((GPUS_PER_NODE * BS_PER_GPU))
if (( MICRO_GLOBAL_BATCH_SIZE > MAX_GLOBAL_BATCH_SIZE )); then
    echo "GPUS_PER_NODE*BS_PER_GPU=${MICRO_GLOBAL_BATCH_SIZE} exceeds MAX_GLOBAL_BATCH_SIZE=${MAX_GLOBAL_BATCH_SIZE}" >&2
    exit 1
fi
GRAD_ACCUM_STEPS=$((MAX_GLOBAL_BATCH_SIZE / MICRO_GLOBAL_BATCH_SIZE))
EFFECTIVE_BATCH_SIZE=$((MICRO_GLOBAL_BATCH_SIZE * GRAD_ACCUM_STEPS))
PEAK_LR="$(awk -v base_lr="${BASE_LR}" -v batch_size="${EFFECTIVE_BATCH_SIZE}" -v reference="${REFERENCE_BATCH_SIZE}" 'BEGIN { printf "%.10g", base_lr * batch_size / reference }')"
REPEAT_SLUG="${STAGE_REPEATS//,/-}"
OUTPUT_DIR="${OUTPUT_DIR:-}"

cd "${PROJECT_ROOT}"
export HF_HOME HF_HUB_OFFLINE
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export TORCH_NCCL_TRACE_BUFFER_SIZE="${TORCH_NCCL_TRACE_BUFFER_SIZE:-2000}"
export TORCH_NCCL_DUMP_ON_TIMEOUT="${TORCH_NCCL_DUMP_ON_TIMEOUT:-1}"

TRAIN_ARGS=(
    --model-variant "${MODEL_VARIANT}"
    --stage-repeats "${STAGE_REPEATS}"
    --data-root "${DATA_ROOT}"
    --output-dir "${OUTPUT_DIR}"
    --batch-size "${BS_PER_GPU}"
    --max-global-batch-size "${MAX_GLOBAL_BATCH_SIZE}"
    --workers "${WORKERS}"
    --epochs "${EPOCHS}"
    --warmup-epochs "${WARMUP_EPOCHS}"
    --base-lr "${BASE_LR}"
    --reference-batch-size "${REFERENCE_BATCH_SIZE}"
    --min-lr "${MIN_LR}"
    --layer-decay "${LAYER_DECAY}"
    --layer-decay-type "${LAYER_DECAY_TYPE}"
    --weight-decay "${WEIGHT_DECAY}"
    --drop-path-rate "${DROP_PATH_RATE}"
    --reprob "${REPROB}"
    --mixup "${MIXUP}"
    --cutmix "${CUTMIX}"
    --smoothing "${SMOOTHING}"
    --aa "${AA}"
    --ema-decay "${EMA_DECAY}"
    --amp --amp-dtype "${AMP_DTYPE}"
    --seed "${SEED}"
    --save-every "${SAVE_EVERY}"
    --wandb-mode "${WANDB_MODE}"
    --wandb-project "${WANDB_PROJECT}"
    --wandb-entity "${WANDB_ENTITY}"
    --wandb-name "${WANDB_NAME}"
    --wandb-group "${WANDB_GROUP}"
    --wandb-dir "${WANDB_DIR}"
)
if [[ -n "${PRETRAINED_CHECKPOINT}" ]]; then
    TRAIN_ARGS+=(--pretrained-checkpoint "${PRETRAINED_CHECKPOINT}")
fi
if [[ -n "${RESUME}" ]]; then
    TRAIN_ARGS+=(--resume "${RESUME}")
fi

# Resolve identity through the same Python code as direct launches, including
# saved names/configuration on resume. Command substitution propagates failures.
IDENTITY="$(WORLD_SIZE="${GPUS_PER_NODE}" "${PYTHON_BIN}" -c '
import os, sys
sys.path.insert(0, "recognition")
import imagenet_recurrent_convnextv2_atto_fcmae_finetune as t
a = t.parse_args(sys.argv[1:])
a.world_size = int(os.environ["WORLD_SIZE"])
c = t.load_resume(a.resume) if a.resume else None
if c:
    if c["world_size"] != a.world_size:
        raise ValueError("Resume world size differs from checkpoint")
    t.restore_resume_arguments(a, c)
t.resolve_grad_accum_steps(a)
r = t.resolve_run_identity(a, c)
print(r["output_dir"])
print(r["project"])
print(r["name"])
' "${TRAIN_ARGS[@]}")"
mapfile -t IDENTITY_PARTS <<< "${IDENTITY}"
OUTPUT_DIR="${IDENTITY_PARTS[0]}"
WANDB_PROJECT="${IDENTITY_PARTS[1]}"
WANDB_NAME="${IDENTITY_PARTS[2]}"
TRAIN_ARGS+=(--output-dir "${OUTPUT_DIR}" --wandb-project "${WANDB_PROJECT}" --wandb-name "${WANDB_NAME}")

COMMAND=(
    "${PYTHON_BIN}" -m torch.distributed.run --standalone --local_addr=127.0.0.1
    --nnodes=1 --nproc_per_node="${GPUS_PER_NODE}"
    recognition/imagenet_recurrent_convnextv2_atto_fcmae_finetune.py "${TRAIN_ARGS[@]}"
)

echo "model=convnextv2_${MODEL_VARIANT}.fcmae stage_repeats=${STAGE_REPEATS}"
echo "gpus=${GPUS_PER_NODE} batch_per_gpu=${BS_PER_GPU} max_global_batch=${MAX_GLOBAL_BATCH_SIZE} accum=${GRAD_ACCUM_STEPS} effective_batch=${EFFECTIVE_BATCH_SIZE}"
echo "epochs=${EPOCHS} warmup=${WARMUP_EPOCHS} base_lr=${BASE_LR} peak_lr=${PEAK_LR} layer_decay=${LAYER_DECAY}"
echo "hf_home=${HF_HOME} offline=${HF_HUB_OFFLINE} pretrained=${PRETRAINED_CHECKPOINT:-timm-cache} resume=${RESUME:-none}"
echo "output_dir=${OUTPUT_DIR} wandb_mode=${WANDB_MODE}"
echo "wandb_project=${WANDB_PROJECT} wandb_name=${WANDB_NAME}"

if [[ "${DRY_RUN}" == "1" ]]; then
    printf 'command='
    printf '%q ' "${COMMAND[@]}"
    printf '\n'
    exit 0
fi

mkdir -p logs "${WANDB_DIR}" "${HF_HOME}"
if [[ "${REQUIRE_CUDA}" == "1" ]]; then
    export EXPECTED_GPUS="${GPUS_PER_NODE}"
    "${PYTHON_BIN}" -c 'import os, torch; n=int(os.environ["EXPECTED_GPUS"]); assert torch.cuda.is_available() and torch.cuda.device_count() >= n, f"CUDA preflight failed: count={torch.cuda.device_count()} expected={n}"; print(f"cuda_preflight=ok torch={torch.__version__}")'
fi

# Resolve and cache the selected FCMAE backbone once before DDP ranks start.
if [[ -z "${RESUME}" && -z "${PRETRAINED_CHECKPOINT}" ]]; then
    "${PYTHON_BIN}" -c 'import sys, timm; timm.create_model(f"convnextv2_{sys.argv[1]}.fcmae", pretrained=True, num_classes=0); print("fcmae_pretrained_cache=ready")' "${MODEL_VARIANT}"
fi

"${COMMAND[@]}"
