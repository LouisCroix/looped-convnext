#!/usr/bin/env bash
#SBATCH --job-name=dino-class-loops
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
cd "${PROJECT_ROOT}"
VIT_CHECKPOINT="${VIT_CHECKPOINT:-outputs/dino_vit/checkpoint_0300.pth}"
CONV_CHECKPOINT="${CONV_CHECKPOINT:-outputs/dino_convnext/checkpoint_0300.pth}"
DATA_ROOT="${DATA_ROOT:-data/imagenet}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/dino_class_loops/${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)}}"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python || command -v python3)}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cmd=("$PYTHON_BIN" dino/analyze_dino_class_loops.py --conv-checkpoint "$CONV_CHECKPOINT"
     --amp-dtype float32 --vit-checkpoint "$VIT_CHECKPOINT" --output-dir "$OUTPUT_DIR" --data-root "$DATA_ROOT" "$@")
if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf '%q ' "${cmd[@]}"
    printf '\n'
else
    exec "${cmd[@]}"
fi
