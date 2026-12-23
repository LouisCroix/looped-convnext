#!/usr/bin/env bash
#SBATCH --job-name=convnext-features
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:15:00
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
CHECKPOINT="${CHECKPOINT:?Set CHECKPOINT to a training checkpoint or an adapted official analysis checkpoint}"
cd "${PROJECT_ROOT}"
test -f "${CHECKPOINT}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export PYTHONUNBUFFERED=1
read -r -a SELECTED_TASKS <<< "${TASKS:-all}"
# Independent cosine locations: post_gelu (default), post_grn (V2), block_output;
# both runs post_gelu and post_grn, with CSI/activation tasks executed only once.
ARGS=(--checkpoint "${CHECKPOINT}" --num-samples "${NUM_SAMPLES:-1000}"
      --num-vis "${NUM_VIS:-8}" --seed "${SEED:-0}" --batch-size "${BATCH_SIZE:-64}"
      --workers "${WORKERS:-8}" --precision "${PRECISION:-bf16}"
      --tasks "${SELECTED_TASKS[@]}" --cosine-tap "${COSINE_TAP:-post_gelu}"
      --vis-images "${VIS_IMAGES:-paper}"
      --csi-num-samples "${CSI_NUM_SAMPLES:-0}")
if [[ -n "${DATA_ROOT:-}" ]]; then ARGS+=(--data-root "${DATA_ROOT}"); fi
# Unset OUTPUT_DIR uses outputs/feature_analysis/<model-run>/<checkpoint-stem>-<path-hash>.
if [[ -n "${OUTPUT_DIR:-}" ]]; then ARGS+=(--output-dir "${OUTPUT_DIR}"); fi
case "${OVERWRITE:-0}" in
    0) ;;
    1) ARGS+=(--overwrite) ;;
    *) echo "OVERWRITE must be 0 or 1" >&2; exit 1 ;;
esac
case "${RENDER_ONLY:-0}" in
    0) ;;
    1) ARGS+=(--render-only) ;;
    *) echo "RENDER_ONLY must be 0 or 1" >&2; exit 1 ;;
esac
COMMAND=("${PYTHON_BIN}" recognition/analyze_recurrent_cnn_features.py "${ARGS[@]}" "$@")
case "${DRY_RUN:-0}" in
    0) exec "${COMMAND[@]}" ;;
    1) printf '%q ' "${COMMAND[@]}"; printf '\n' ;;
    *) echo "DRY_RUN must be 0 or 1" >&2; exit 1 ;;
esac
