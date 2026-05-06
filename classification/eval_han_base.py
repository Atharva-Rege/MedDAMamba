import os, sys, argparse, copy, json
import numpy as np

import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.metrics import (roc_curve, auc, precision_recall_curve,
                              classification_report)

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from train_han_base import build_han_model, evaluate, compute_metrics
from dataset_han_base import build_han_loaders


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data_root', default=os.environ.get('HAN_DATA_ROOT', './HaN_datasetV3'))
    p.add_argument('--csv_path',  default='')
    p.add_argument('--output',    default='./han_output_base')
    p.add_argument('--model_variant', default='tiny', choices=['tiny', 'base'])
    p.add_argument('--cfg',           default='')
    p.add_argument('--batch_size',    type=int, default=32)
    p.add_argument('--num_workers',   type=int, default=2)
    p.add_argument('--img_size',      type=int, default=224)
    p.add_argument('--num_classes',   type=int, default=2)
    p.add_argument('--use_checkpoint', action='store_true')
    args = p.parse_args()
    if not args.csv_path:
        args.csv_path = os.path.join(args.data_root, 'metadata.csv')
    return args


def main():
    args = parse_args()

    variant_cfgs = {
        'tiny': os.path.join(_THIS_DIR, 'configs/damamba_tiny_han.yaml'),
        'base': os.path.join(_THIS_DIR, 'configs/damamba_base_han.yaml'),
    }
    if not args.cfg:
        args.cfg = variant_cfgs[args.model_variant]

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}  |  Model: DAMamba-{args.model_variant.upper()}')

    std_path = os.path.join(args.output, 'best_ckpt.pth')
    ema_path = os.path.join(args.output, 'best_ckpt_ema.pth')
    std_ckpt = torch.load(std_path, map_location=device, weights_only=False)
    ema_ckpt = torch.load(ema_path, map_location=device, weights_only=False)

    model = build_han_model(args.cfg, pretrained_path=None,
                            num_classes=args.num_classes,
                            use_checkpoint=args.use_checkpoint).to(device)
    model.load_state_dict(std_ckpt['model'])
    print(f'Standard model: epoch {std_ckpt["epoch"]+1}, '
          f'best_val_F1={std_ckpt.get("best_val_f1",0):.4f}')

    ema_model = build_han_model(args.cfg, pretrained_path=None,
                                num_classes=args.num_classes,
                                use_checkpoint=args.use_checkpoint).to(device)
    ema_model.load_state_dict(
        {k: v.to(device) for k, v in ema_ckpt['ema_shadow'].items()})
    print(f'EMA model:      epoch {ema_ckpt["epoch"]+1}, '
          f'best_val_F1={ema_ckpt.get("best_val_f1_ema",0):.4f}')

    _, _, test_loader, _ = build_han_loaders(
        args.data_root, args.csv_path,
        batch_size=args.batch_size, num_workers=args.num_workers,
        img_size=args.img_size)
    criterion = torch.nn.CrossEntropyLoss()

    print('\n--- Standard model ---')
    _, _, probs, preds, labels = evaluate(model, test_loader, criterion, device)
    metrics, cm = compute_metrics(labels, preds, probs, split='Test (Standard)')

    print('\n--- EMA model ---')
    _, _, probs_ema, preds_ema, _ = evaluate(ema_model, test_loader, criterion, device)
    metrics_ema, cm_ema = compute_metrics(labels, preds_ema, probs_ema,
                                          split='Test (EMA)')

    out_json = os.path.join(args.output, 'test_metrics.json')
    with open(out_json, 'w') as f:
        json.dump({'standard': metrics, 'ema': metrics_ema}, f, indent=2)
    print(f'Metrics saved to {out_json}')

    # ── Visualisation ──
    la = np.array(labels); pa = np.array(probs); pe = np.array(probs_ema)
    fig, axes = plt.subplots(1, 3, figsize=(20, 5))

    sns.heatmap(cm, annot=True, fmt='d', cmap='Purples', ax=axes[0],
                xticklabels=['No Tumor', 'Tumor'],
                yticklabels=['No Tumor', 'Tumor'])
    axes[0].set_title('Confusion Matrix', fontsize=12)
    axes[0].set_ylabel('True Label'); axes[0].set_xlabel('Predicted Label')

    colors = ['steelblue', 'darkorange']
    for arr, name, col in [(pa, 'Standard', colors[0]), (pe, 'EMA', colors[1])]:
        fpr, tpr, _ = roc_curve(la, arr)
        axes[1].plot(fpr, tpr, color=col, linewidth=1.8,
                     label=f'{name} (AUC={auc(fpr, tpr):.4f})')
    axes[1].plot([0, 1], [0, 1], 'k--', linewidth=1)
    axes[1].set(xlim=[0, 1], ylim=[0, 1.02], xlabel='FPR', ylabel='TPR',
                title='ROC Curve')
    axes[1].legend(loc='lower right', fontsize=9); axes[1].grid(alpha=0.3)

    for arr, name, col in [(pa, 'Standard', colors[0]), (pe, 'EMA', colors[1])]:
        p_arr, r_arr, _ = precision_recall_curve(la, arr)
        axes[2].plot(r_arr, p_arr, color=col, linewidth=1.8,
                     label=f'{name} (AUC={auc(r_arr, p_arr):.4f})')
    axes[2].set(xlabel='Recall', ylabel='Precision',
                title='Precision-Recall Curve')
    axes[2].legend(loc='upper right', fontsize=9); axes[2].grid(alpha=0.3)

    plt.suptitle(f'DAMamba-{args.model_variant.upper()} | HaN CT',
                 fontsize=13, y=1.02)
    plt.tight_layout()
    plot_path = os.path.join(args.output, 'evaluation_plots.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Plot saved to {plot_path}')

    # ── Summary table ──
    rows = []
    for name, m in [('Standard', metrics), ('EMA', metrics_ema)]:
        rows.append({'Model':        name,
                     'Accuracy (%)': f"{m['accuracy']:.2f}",
                     'AUC-ROC':      f"{m['auc_roc']:.4f}",
                     'F1':           f"{m['f1']:.4f}",
                     'Precision':    f"{m['precision']:.4f}",
                     'Recall':       f"{m['recall_sensitivity']:.4f}",
                     'Specificity':  f"{m['specificity']:.4f}",
                     'MCC':          f"{m['mcc']:.4f}"})
    df = pd.DataFrame(rows).set_index('Model')
    print('\n=== Test Metrics ===')
    print(df.to_string())
    print('\n=== Classification Report (Standard) ===')
    print(classification_report(np.array(labels), preds,
                                target_names=['No Tumor', 'Tumor']))
    summary_path = os.path.join(args.output, 'test_metrics_summary.csv')
    df.to_csv(summary_path)
    print(f'Summary saved to {summary_path}')


if __name__ == '__main__':
    main()
