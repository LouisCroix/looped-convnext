#!/usr/bin/env bash
#SBATCH --job-name=large-fcmae-ft
#SBATCH --gres=gpu:4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
export MODEL_VARIANT=large
export STAGE_REPEATS="${STAGE_REPEATS:-2,2,2,2}"
export BS_PER_GPU="${BS_PER_GPU:-64}"
# No B:USR1 pre-warning: the shared Bash launcher does not forward it.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -d "${SCRIPT_DIR}/../../recognition/script" ]]; then
    PROJECT_ROOT="${PROJECT_ROOT:-$(cd -- "${SCRIPT_DIR}/../.." && pwd)}"
else
    # Slurm executes a spooled copy outside the repository.
    PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
fi
export PROJECT_ROOT
exec bash "${PROJECT_ROOT}/recognition/script/run_imagenet_recurrent_convnextv2_atto_fcmae_finetune.sh"
