#!/usr/bin/env bash
# ============================================================================
# Trains and tests four ImageNet-pretrained baselines:
#   resnet50, densenet121, efficientnet_b0, mobilenet_v2
#
# Usage:
#   bash run_ablation.sh
#
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

HAN_DATA_ROOT="${HAN_DATA_ROOT:-./HaN_datasetV3}"
CKPT_DIR="${CKPT_DIR:-./han_output_ablation}"
EPOCHS="${EPOCHS:-10}"
BATCH_SIZE="${BATCH_SIZE:-64}"

export HAN_DATA_ROOT
mkdir -p "$CKPT_DIR"

echo "============================================================"
echo "  HaN_Classification_Ablation — terminal run"
echo "  data    : $HAN_DATA_ROOT"
echo "  ckpt    : $CKPT_DIR"
echo "  epochs  : $EPOCHS"
echo "  batch   : $BATCH_SIZE"
echo "============================================================"

python run_classification_ablation.py \
    --data_root  "$HAN_DATA_ROOT" \
    --ckpt_dir   "$CKPT_DIR" \
    --epochs     "$EPOCHS" \
    --batch_size "$BATCH_SIZE" \
    --num_workers 4
