#!/usr/bin/env bash
# ============================================================================
# Adds the three novelties on top of the base pipeline:
#   N1 MedHead, N2 FourierAmplitudeSwap, N3 BayTTA (eval-time).
#
# Usage:
#   bash run_han_novel.sh                       # train + eval, DAMamba-T
#   MODEL_VARIANT=base bash run_han_novel.sh    # train + eval, DAMamba-B
#   MODE=train bash run_han_novel.sh            # train only
#   MODE=eval  bash run_han_novel.sh            # eval only
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MODE="${MODE:-all}"
MODEL_VARIANT="${MODEL_VARIANT:-tiny}"
HAN_DATA_ROOT="${HAN_DATA_ROOT:-./HaN_datasetV3}"
OUTPUT_DIR="${OUTPUT_DIR:-./han_output_novel}"
EPOCHS="${EPOCHS:-50}"
N_AUG="${N_AUG:-16}"

if [[ "$MODEL_VARIANT" == "tiny" ]]; then
    PRETRAINED_DEFAULT="./checkpoints/DAMamba-T.pth"
    EXTRA_TRAIN_ARGS=(--batch_size 32 --lr 5e-5 --accumulation_steps 1)
else
    PRETRAINED_DEFAULT="./checkpoints/DAMamba-B.pth"
    EXTRA_TRAIN_ARGS=(--batch_size 16 --lr 3e-5 --accumulation_steps 2 --use_checkpoint)
fi
PRETRAINED="${PRETRAINED:-$PRETRAINED_DEFAULT}"

export HAN_DATA_ROOT
mkdir -p "$OUTPUT_DIR"

echo "============================================================"
echo "  DAMamba_HaN_Novelties_v4 — terminal run"
echo "  variant : $MODEL_VARIANT"
echo "  data    : $HAN_DATA_ROOT"
echo "  output  : $OUTPUT_DIR"
echo "  ckpt    : $PRETRAINED"
echo "  mode    : $MODE"
echo "============================================================"

if [[ "$MODE" == "all" || "$MODE" == "train" ]]; then
    python train_han_novel.py \
        --data_root       "$HAN_DATA_ROOT" \
        --pretrained      "$PRETRAINED" \
        --output          "$OUTPUT_DIR" \
        --model_variant   "$MODEL_VARIANT" \
        --epochs          "$EPOCHS" \
        --warmup_epochs   5 \
        --freeze_backbone_epochs 3 \
        --min_lr          1e-6 \
        --warmup_lr       1e-7 \
        --weight_decay    0.05 \
        --layer_decay     0.75 \
        --clip_grad       5.0 \
        --label_smoothing 0.1 \
        --focal_gamma     2.0 \
        --mixup           0.0 \
        --cutmix          0.0 \
        --ema_decay       0.999 \
        --mesa            0.5 \
        --num_workers     2 \
        --seed            42 \
        --img_size        224 \
        --fourier_swap_p     0.5 \
        --fourier_swap_alpha 0.2 \
        "${EXTRA_TRAIN_ARGS[@]}"
fi

if [[ "$MODE" == "all" || "$MODE" == "eval" ]]; then
    EVAL_EXTRA=()
    if [[ "$MODEL_VARIANT" == "base" ]]; then
        EVAL_EXTRA=(--use_checkpoint)
    fi
    python eval_han_novel.py \
        --data_root     "$HAN_DATA_ROOT" \
        --output        "$OUTPUT_DIR" \
        --model_variant "$MODEL_VARIANT" \
        --batch_size    32 \
        --num_workers   2 \
        --img_size      224 \
        --n_aug         "$N_AUG" \
        "${EVAL_EXTRA[@]}"
fi
