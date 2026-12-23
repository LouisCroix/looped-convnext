#!/usr/bin/env bash
#SBATCH --job-name=dino-vit-diagnostics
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
export PROJECT_ROOT
# Require an explicit run so this entrypoint cannot evaluate the default ConvNeXt run.
: "${RUN_DIR:?Set RUN_DIR to the Looped ViT DINO run containing numbered checkpoints}"
export RUN_DIR
export MODEL_TYPE=vit
export OUTPUT_DIR="${OUTPUT_DIR:-outputs/dino_vit_diagnostics/${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)}}"
exec bash "${PROJECT_ROOT}/dino/script/run_dino_diagnostics.sh" "$@"
