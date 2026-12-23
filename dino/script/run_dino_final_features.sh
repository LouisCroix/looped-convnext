#!/usr/bin/env bash
#SBATCH --job-name=dino-final-features
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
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
DATA_ROOT="${DATA_ROOT:-data/imagenet}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/outputs/dino_final_features/${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)}}"
TASK_ARGS=()
if [[ -n "${TASKS:-}" ]]; then
    read -r -a TASK_ARGS <<< "${TASKS}"
    TASK_ARGS=(--tasks "${TASK_ARGS[@]}")
fi
COMMAND=("${PYTHON_BIN}" "${PROJECT_ROOT}/dino/analyze_dino_final_features.py"
    --data-root "${DATA_ROOT}" --output-dir "${OUTPUT_DIR}" "${TASK_ARGS[@]}"
    --batch-size "${BATCH_SIZE:-64}" --workers "${WORKERS:-8}" --cpu-threads "${CPU_THREADS:-1}"
    --precision "${PRECISION:-fp32}" --seed "${SEED:-0}"
    --class-per-class "${CLASS_PER_CLASS:-0}" --class-limit "${CLASS_LIMIT:-0}"
    --pca-dim "${PCA_DIM:-30}" --perplexity "${PERPLEXITY:-20}"
    --learning-rate "${LEARNING_RATE:-200}" --tsne-iterations "${TSNE_ITERATIONS:-5000}"
    --match-classes "${MATCH_CLASSES:-341}" --match-per-class "${MATCH_PER_CLASS:-3}"
    --foreground-side "${FOREGROUND_SIDE:-positive}" --nms-radius "${NMS_RADIUS:-2}"
    --max-matches "${MAX_MATCHES:-20}")
for parameter in OFFICIAL_WEIGHTS OFFICIAL_SOURCE PAIRS_MANIFEST CLASS_NAMES DEVICE CONV_STAGE; do
    if [[ -n "${!parameter:-}" ]]; then
        flag="${parameter,,}"
        COMMAND+=("--${flag//_/-}" "${!parameter}")
    fi
done
COMMAND+=("$@")
if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf '%q ' "${COMMAND[@]}"
    printf '\n'
    exit 0
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${CPU_THREADS:-1}}"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/dino-final-features-matplotlib-${USER:-user}}"
cd "${PROJECT_ROOT}"
exec "${COMMAND[@]}"
