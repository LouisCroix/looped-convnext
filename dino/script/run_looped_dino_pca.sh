#!/usr/bin/env bash
#SBATCH --job-name=looped-dino-pca
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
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
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/outputs/looped_dino_pca/${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)}}"
COMMAND=("${PYTHON_BIN}" "${PROJECT_ROOT}/dino/analyze_looped_dino_pca.py"
    --data-root "${DATA_ROOT}" --output-dir "${OUTPUT_DIR}"
    --batch-size "${BATCH_SIZE:-8}" --workers "${WORKERS:-8}"
    --precision "${PRECISION:-fp32}" --seed "${SEED:-0}"
    --vis-classes "${VIS_CLASSES:-8}" --vis-per-class "${VIS_PER_CLASS:-3}"
    --stats-per-class "${STATS_PER_CLASS:-1}" --max-positions "${MAX_POSITIONS:-64}")
[[ -z "${OFFICIAL_WEIGHTS:-}" ]] || COMMAND+=(--official-weights "${OFFICIAL_WEIGHTS}")
[[ -z "${OFFICIAL_SOURCE:-}" ]] || COMMAND+=(--official-source "${OFFICIAL_SOURCE}")
[[ -z "${VIS_MANIFEST:-}" ]] || COMMAND+=(--vis-manifest "${VIS_MANIFEST}")
[[ -z "${DEVICE:-}" ]] || COMMAND+=(--device "${DEVICE}")
COMMAND+=("$@")
if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf '%q ' "${COMMAND[@]}"
    printf '\n'
    exit 0
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/looped-dino-pca-matplotlib-${USER:-user}}"
cd "${PROJECT_ROOT}"
exec "${COMMAND[@]}"
