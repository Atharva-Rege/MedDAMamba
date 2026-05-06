# MedDAMamba - Head-and-Neck CT Tumor Classification

MedDAMamba adapts the [DAMamba](https://github.com/ltzovo/DAMamba) (Vision State-Space
Model with Dynamic Adaptive Scan) backbone for **binary tumor
classification** on Head-and-Neck (HaN) CT axial slices. It packages three
runnable pipelines:

| Pipeline      | Notebook source                       | What it does                                                                                  |
| ------------- | ------------------------------------- | --------------------------------------------------------------------------------------------- |
| **Base**      | `DAMamba_HaN_Base_v4.ipynb`           | Fine-tunes DAMamba-T / DAMamba-B with LLRD, Focal Loss, EMA, MESA, weighted sampler.          |
| **Novelties** | `DAMamba_HaN_Novelties_v4.ipynb`      | Base + **MedHead** (N1), **FourierAmplitudeSwap** (N2), **BayTTA** test-time aggregation (N3). |
| **Ablation**  | `HaN_Classification_Ablation.ipynb`   | Trains four ImageNet baselines (ResNet50 / DenseNet121 / EfficientNet-B0 / MobileNet-v2) and writes `model_comparison.csv`. |

Each pipeline lives in its own set of files under `classification/` and
runs independently of the others.

---

## 📁 Directory Layout (after setup)

```
DAMamba/
└── classification/
    ├── configs/
    │   ├── damamba_tiny_han.yaml          ← fine-tuning config (DAMamba-T)
    │   ├── damamba_base_han.yaml          ← fine-tuning config (DAMamba-B)
    │   └── DAMamba/                       ← original ImageNet configs
    ├── dataset_han_base.py                ← dataset (Base pipeline)
    ├── train_han_base.py                  ← training (Base pipeline)
    ├── eval_han_base.py                   ← evaluation (Base pipeline)
    ├── run_han_base.sh                    ← terminal runner (Base pipeline)
    ├── dataset_han_novel.py               ← dataset (Novelties pipeline)
    ├── train_han_novel.py                 ← training (Novelties pipeline)
    ├── eval_han_novel.py                  ← evaluation (Novelties pipeline)
    ├── run_han_novel.sh                   ← terminal runner (Novelties pipeline)
    ├── run_classification_ablation.py     ← ablation
    ├── run_ablation.sh                    ← terminal runner (Ablation pipeline)
    ├── checkpoints/                       ← (you create) DAMamba-T.pth / DAMamba-B.pth
    ├── HaN_dataset/                     ← (To be placed)
    ├── han_output_base/                   ← (auto-created) Base outputs
    ├── han_output_novel/                  ← (auto-created) Novelties outputs
    └── han_output_ablation/               ← (auto-created) Ablation outputs
```

The dataset and checkpoint paths are not hard-coded, every script accepts
either CLI flags or environment variables, so you can keep them anywhere
on disk (see the examples below).

---

## 🛠️ Setup

### 1. Install dependencies

```bash
cd classification
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Build the custom CUDA extensions used by DAMamba

(only needed for the Base and Novelties pipelines, the Ablation pipeline
runs on stock torchvision models)

```bash
cd classification/models/selective_scan
pip install .

cd ../ops_dcnv3
sh ./make.sh
```

If you are on PyTorch ≥ 2.0 and the DCNv3 build fails on
`AT_DISPATCH_FLOATING_TYPES_AND_HALF`, apply the same patch the notebook
uses:

```python
# in classification/models/ops_dcnv3/src/cuda/dcnv3_cuda.cu
AT_DISPATCH_FLOATING_TYPES_AND_HALF(input.type(), ...)
# →
AT_DISPATCH_FLOATING_TYPES_AND(at::kHalf, input.scalar_type(), ...)
```

### 3. Download the pre-trained DAMamba checkpoints

Get the checkpoints avaiabe for DAMamba-T from [DAMamba](https://github.com/ltzovo/DAMamba) and put them under `classification/checkpoints/` (or anywhere and pass the
path through `PRETRAINED=...`):


### 4. Dataset

The pipelines expect the **HaN_dataset** layout used by the notebooks:

```
HaN_dataset/
├── metadata.csv              # columns: name, set ∈ {train,val,test}, tumor ∈ {yes,no}
├── train/images/*.png
├── val/images/*.png
└── test/images/*.png
```

Place (or symlink) the dataset at `classification/HaN_dataset/`
or anywhere you like, then point to it via `HAN_DATA_ROOT=...`.

---

## 🚀 Usage

All shell runners accept overrides via environment variables and have
sensible defaults. Run them from inside the `classification/` directory.

### Base pipeline - `DAMamba_HaN_Base_v4`

Train + evaluate DAMamba-T (default):

```bash
cd classification
bash run_han_base.sh
```

Train + evaluate DAMamba-B:

```bash
MODEL_VARIANT=base bash run_han_base.sh
```

Custom dataset / checkpoint / output paths:

```bash
HAN_DATA_ROOT=/data/HaN_datasetV3 \
PRETRAINED=/data/ckpts/DAMamba-T.pth \
OUTPUT_DIR=/data/runs/han_base_run1 \
EPOCHS=50 \
bash run_han_base.sh
```

Train only / eval only:

```bash
MODE=train bash run_han_base.sh
MODE=eval  bash run_han_base.sh
```

**Outputs** land in `OUTPUT_DIR` (default `./han_output_base`):
- `best_ckpt.pth`, `best_ckpt_ema.pth`, `latest_ckpt.pth`
- `train_log.txt`, TensorBoard logs in `tensorboard/`
- `test_metrics.json`, `test_metrics_summary.csv`, `evaluation_plots.png`

### Novelties pipeline - `DAMamba_HaN_Novelties_v4`

Same commands, just swap the script. Adds **MedHead** (replaces the
classifier head), **FourierAmplitudeSwap** (training-time CT scanner
domain augmentation), and **BayTTA** (16 augmented views aggregated by
inverse-entropy BMA at test time).

```bash
cd classification

# Train + evaluate (Standard + EMA + BayTTA-EMA), DAMamba-T
bash run_han_novel.sh

# Same, but DAMamba-B
MODEL_VARIANT=base bash run_han_novel.sh

# Custom paths and BayTTA augmentation count
HAN_DATA_ROOT=/data/HaN_datasetV3 \
PRETRAINED=/data/ckpts/DAMamba-T.pth \
OUTPUT_DIR=/data/runs/han_novel_run1 \
N_AUG=16 \
bash run_han_novel.sh
```

**Outputs** land in `OUTPUT_DIR` (default `./han_output_novel`):
same artefacts as the Base pipeline, plus a `BayTTA-EMA` row in the
metrics summary and ROC/PR curves.

### Ablation pipeline - `HaN_Classification_Ablation`

Trains four ImageNet-pretrained baselines (skipped
automatically if a per-model checkpoint already exists), then evaluates
them on the test split.

```bash
cd classification
bash run_ablation.sh
```

Custom run:

```bash
HAN_DATA_ROOT=/data/HaN_datasetV3 \
CKPT_DIR=/data/runs/han_ablation_run1 \
EPOCHS=10 \
BATCH_SIZE=64 \
bash run_ablation.sh
```

**Outputs** land in `CKPT_DIR` (default `./han_output_ablation`):
- `resnet50_best.pth`, `densenet121_best.pth`,
  `efficientnet_b0_best.pth`, `mobilenet_v2_best.pth`
- `model_comparison.csv`, sorted by ROC-AUC, includes ROC-AUC,
  PR-AUC, Accuracy, Balanced-Acc, Precision, Recall, Specificity, F1.

---

## ⚙️ Calling the Python scripts directly

The shell runners are thin wrappers; you can call any script by hand if
you need a non-default flag.

```bash
# Base - train
python train_han_base.py \
    --data_root  ./HaN_datasetV3 \
    --pretrained ./checkpoints/DAMamba-T.pth \
    --output     ./han_output_base \
    --model_variant tiny \
    --epochs 50 --batch_size 32 --lr 5e-5

# Base - evaluate
python eval_han_base.py \
    --data_root ./HaN_datasetV3 \
    --output    ./han_output_base \
    --model_variant tiny

# Novelties - train (adds Fourier swap)
python train_han_novel.py \
    --data_root  ./HaN_datasetV3 \
    --pretrained ./checkpoints/DAMamba-T.pth \
    --output     ./han_output_novel \
    --model_variant tiny \
    --fourier_swap_p 0.5 --fourier_swap_alpha 0.2

# Novelties - evaluate (Standard + EMA + BayTTA)
python eval_han_novel.py \
    --data_root ./HaN_datasetV3 \
    --output    ./han_output_novel \
    --model_variant tiny \
    --n_aug 16

# Ablation - train + test all four backbones
python run_classification_ablation.py \
    --data_root ./HaN_datasetV3 \
    --ckpt_dir  ./han_output_ablation \
    --epochs    10 --batch_size 64
```

`python <script>.py --help` lists every flag.

---

## 🧠 What's inside

**Base improvements** (carried into both Base and Novelties):

| ID | Improvement |
|----|-------------|
| I1 | Layer-wise LR decay (LLRD, decay = 0.75) |
| I2 | Weight-decay skip on norms & biases |
| I3 | Focal Loss (γ = 2) |
| I4 | Best-checkpoint selection by val F1 (not accuracy) |
| I5 | EMA decay 0.999 (calibrated for 50-epoch fine-tune) |
| I6 | MESA self-distillation activated at 60 % of epochs |
| I7 | EMA sync once per epoch (not per batch) |
| I8 | `cudnn.benchmark=False` with `deterministic=True` |
| I9 | DAMamba-B support via `--model_variant base --use_checkpoint` |

**Novelties** (Novelties pipeline only):

| ID | Novelty | Where it lives |
|----|---------|----------------|
| N1 | **MedHead:** GAP → LayerNorm → depthwise Conv1d → GELU → Dropout → Linear | `MedHead` in `train_han_novel.py` |
| N2 | **FourierAmplitudeSwap:** batch-level Fourier amplitude mixing, phase preserved | `FourierAmplitudeSwap` in `train_han_novel.py` |
| N3 | **BayTTA:** 16 augmented views, BMA-weighted by inverse predictive entropy | `evaluate_with_baytta` in `train_han_novel.py`, used by `eval_han_novel.py` |

---

## 💌 Acknowledgements

This work is built on top of the original
[DAMamba repository](https://github.com/ltzovo/DAMamba), the backbone,
config system, custom CUDA kernels (`selective_scan`, `ops_dcnv3`), and
training utilities all come from there. We gratefully reuse their
ImageNet-pretrained checkpoints (DAMamba-T / DAMamba-S / DAMamba-B) for
medical-domain fine-tuning.

```bibtex
@article{li2025damamba,
  title   = {DAMamba: Vision State Space Model with Dynamic Adaptive Scan},
  author  = {Li, Tanzhe and Li, Caoshuo and Lyu, Jiayi and Pei, Hongjuan and Zhang, Baochang and Jin, Taisong and Ji, Rongrong},
  journal = {arXiv preprint arXiv:2502.12627},
  year    = {2025}
}
```

DAMamba itself builds on
[Mamba](https://github.com/state-spaces/mamba),
[VMamba](https://github.com/MzeroMiko/VMamba),
[Swin-Transformer](https://github.com/microsoft/Swin-Transformer),
[InternImage](https://github.com/OpenGVLab/InternImage), and
[OpenMMLab](https://github.com/open-mmlab) — credit to all of them.

The MedHead design is inspired by
[MedMamba](https://arxiv.org/abs/2403.03849) (Yue & Li, 2024);
FourierAmplitudeSwap follows
[FDA](https://openaccess.thecvf.com/content_CVPR_2020/html/Yang_FDA_Fourier_Domain_Adaptation_for_Semantic_Segmentation_CVPR_2020_paper.html)
(Yang & Soatto, CVPR 2020); BayTTA follows
[Siddiqui et al., 2024](https://arxiv.org/abs/2406.17640).

## 🎫 License

Released under the [Apache 2.0 license](LICENSE).
