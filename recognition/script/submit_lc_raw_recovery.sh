#!/usr/bin/env bash
# Run with bash from the login node. Each new run gets an isolated directory.
set -euo pipefail
export PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
cd "$PROJECT_ROOT"
export PYTHON_BIN="${PYTHON_BIN:-$(command -v python || command -v python3)}"
export V=2 CONV_MODEL=t MIDLOOP=0
export EPOCHS=300 WARMUP_EPOCHS=20 GPUS_PER_NODE=4 GLOBAL_BATCH_SIZE=4096 WORKERS=8 SEED=0
export BASE_LR=0.004 REFERENCE_BATCH_SIZE=4096 DROP_PATH_RATE=0.1 AMP_DTYPE=bfloat16 SAVE_EVERY=25
export WANDB_MODE=offline WANDB_PROJECT=lc-raw-recovery DRY_RUN=0
unset WANDB_RUN_ID WANDB_RESUME WANDB_SWEEP_ID GRAD_ACCUM_STEPS
root="$PROJECT_ROOT/outputs_raw_recovery"
launcher=recognition/script/run_imagenet_recurrent_cnn_official.sh
if [[ ${1:-} == --dry-run ]]; then
    shift
    export DRY_RUN=1
    root=$(mktemp -d)
fi
usage() {
    echo "Usage: bash $0 [--dry-run] LC-A|LC-P|LC-11.9|LC-F|LC-N [previous-run-directory]" >&2
    exit 2
}
(( $# == 1 || $# == 2 )) || usage
model=$1
case "$model" in
    LC-A)    ARR1=1,1,2,0; ARR2=3,3,6,0; BS_PER_GPU=512 ;;
    LC-P)    ARR1=3,3,1,1; ARR2=1,1,9,3; BS_PER_GPU=256 ;;
    LC-11.9) ARR1=3,3,3,1; ARR2=1,1,3,3; BS_PER_GPU=512 ;;
    LC-F)    ARR1=3,3,3,0; ARR2=1,1,4,0; BS_PER_GPU=512 ;;
    LC-N)    ARR1=3,3,6,1; ARR2=1,1,5,3; BS_PER_GPU=256 ;;
    *) usage ;;
esac
export ARR1 ARR2 BS_PER_GPU
arch="convnextV2_ARR1-${ARR1//,/-}_ARR2-${ARR2//,/-}"
export RESUME=""
if (( $# == 2 )); then
    run=$(realpath -e "$2")
    [[ $(dirname "$run") == "$PROJECT_ROOT/outputs_raw_recovery" && ${run##*/} == "$model"-* ]] || usage
else
    mkdir -p "$root"
    run=$(mktemp -d "$root/$model-XXXXXXXX")
fi
export OUTPUT_DIR="$run/${arch}_REG-0-0-0-0"
export WANDB_NAME="${run##*/}" WANDB_DIR="$run/wandb"
export WANDB_CACHE_DIR="$run/cache" WANDB_DATA_DIR="$run/wandb-data" WANDB_CONFIG_DIR="$run/wandb-config"
export TRITON_CACHE_DIR="$run/triton"
if (( $# == 2 )); then
    export RESUME="$OUTPUT_DIR/checkpoint_latest.pt"
    [[ -f $RESUME && $(realpath "$RESUME") == "$RESUME" && ! -e $OUTPUT_DIR/checkpoint_final.pt ]] || {
        echo "Expected an unfinished recovery with a local checkpoint_latest.pt" >&2; exit 1;
    }
elif [[ $model != LC-F && $model != LC-N ]]; then
    src="$PROJECT_ROOT/outputs/imagenet_recurrent_official_${arch}_ep300_warmup20_gbs4096_seed0/checkpoint_epoch_0275.pt"
    mkdir -p "$OUTPUT_DIR"
    export RESUME="$OUTPUT_DIR/checkpoint_epoch_0275.pt"
    # The trainer resolves output_dir from the resume file. Fork the training
    # state in the new directory, without linking the original W&B run.
    "$PYTHON_BIN" - "$src" "$RESUME" <<'PY'
import sys
import torch
sys.path.insert(0, "recognition")
import imagenet_recurrent_cnn_official as train

source, dest = sys.argv[1:]
state = train._load_checkpoint(source)
if state["epoch"] != 274 or state["world_size"] != 4:
    raise ValueError("Expected epoch 275 on four GPUs")
state["wandb"] = {}
with open(dest, "xb") as stream:
    torch.save(state, stream)
PY
fi
printf 'Run directory: %s\n' "$run"
if [[ $DRY_RUN == 1 ]]; then
    bash "$launcher"
else
    sbatch --export=ALL --chdir="$PROJECT_ROOT" --job-name="raw-$model" \
        --output="$run/%x-%j.out" --error="$run/%x-%j.err" "$launcher"
fi
