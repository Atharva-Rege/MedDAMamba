"""
Trains four ImageNet-pretrained backbones (resnet50, densenet121,
efficientnet_b0, mobilenet_v2) for binary head-and-neck CT tumor
classification, skipping any model whose checkpoint already exists in
--ckpt_dir, then evaluates each on the test split and writes
model_comparison.csv.
"""

import os
import argparse
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from torchvision import transforms, models

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (classification_report, roc_auc_score,
                              average_precision_score, confusion_matrix,
                              accuracy_score, precision_score, recall_score,
                              f1_score, balanced_accuracy_score)
from tqdm import tqdm


# ══════════════════════════════════════════════════════════════════════════
# Dataset
# ══════════════════════════════════════════════════════════════════════════

class TumorDataset(Dataset):
    def __init__(self, df, root_dir, transform=None):
        self.df = df.reset_index(drop=True)
        self.root_dir = root_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(
            self.root_dir, row["set"], "images", row["name"])
        image = Image.open(img_path).convert("RGB")
        label = 1 if row["tumor"] == "yes" else 0
        if self.transform:
            image = self.transform(image)
        return image, label


def make_transforms():
    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])
    return train_tf, val_tf


# ══════════════════════════════════════════════════════════════════════════
# Models
# ══════════════════════════════════════════════════════════════════════════

def get_model(name, device):
    if name == "resnet50":
        model = models.resnet50(pretrained=True)
        model.fc = nn.Linear(model.fc.in_features, 1)
    elif name == "densenet121":
        model = models.densenet121(pretrained=True)
        model.classifier = nn.Linear(model.classifier.in_features, 1)
    elif name == "efficientnet_b0":
        model = models.efficientnet_b0(pretrained=True)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
    elif name == "mobilenet_v2":
        model = models.mobilenet_v2(pretrained=True)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
    else:
        raise ValueError(f"Unknown model: {name}")
    return model.to(device)


# ══════════════════════════════════════════════════════════════════════════
# Train / Evaluate
# ══════════════════════════════════════════════════════════════════════════

def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for images, labels in tqdm(loader, leave=False):
        images = images.to(device)
        labels = labels.float().unsqueeze(1).to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def evaluate(model, loader, device, threshold=0.5):
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.sigmoid(outputs).cpu().numpy()
            preds.extend(probs)
            targets.extend(labels.numpy())

    preds = np.array(preds).flatten()
    targets = np.array(targets)

    roc_auc = roc_auc_score(targets, preds)
    pr_auc  = average_precision_score(targets, preds)

    preds_bin = (preds > threshold).astype(int)
    acc       = accuracy_score(targets, preds_bin)
    precision = precision_score(targets, preds_bin, zero_division=0)
    recall    = recall_score(targets, preds_bin, zero_division=0)
    f1        = f1_score(targets, preds_bin, zero_division=0)
    bal_acc   = balanced_accuracy_score(targets, preds_bin)

    cm = confusion_matrix(targets, preds_bin)
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    specificity = tn / (tn + fp + 1e-8)
    sensitivity = recall

    print("\nClassification Report:")
    print(classification_report(targets, preds_bin, zero_division=0))
    print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"PR-AUC : {pr_auc:.4f}")
    print(f"Accuracy        : {acc:.4f}")
    print(f"Balanced Acc    : {bal_acc:.4f}")
    print(f"Precision       : {precision:.4f}")
    print(f"Recall (Sens)   : {sensitivity:.4f}")
    print(f"Specificity     : {specificity:.4f}")
    print(f"F1 Score        : {f1:.4f}")
    print(f"TN: {tn}, FP: {fp}, FN: {fn}, TP: {tp}")

    return {
        "roc_auc": roc_auc,
        "pr_auc":  pr_auc,
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "precision": precision,
        "recall":    sensitivity,
        "specificity": specificity,
        "f1":        f1,
    }


def train_model(model_name, train_loader, val_loader, ckpt_path,
                class_weights, device, epochs):
    print(f"\nTraining {model_name}")

    model = get_model(model_name, device)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2)
    criterion = nn.BCEWithLogitsLoss(pos_weight=class_weights[1])

    best_auc = 0.0
    for epoch in range(epochs):
        print(f"\nEpoch {epoch + 1}")
        train_loss = train_epoch(model, train_loader, optimizer,
                                 criterion, device)
        print(f"Train Loss: {train_loss:.4f}")

        val_metrics = evaluate(model, val_loader, device)
        val_auc = val_metrics["roc_auc"]
        scheduler.step(val_auc)

        if val_auc > best_auc:
            best_auc = val_auc
            torch.save({
                "model_name":           model_name,
                "epoch":                epoch,
                "model_state_dict":     model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_auc":              val_auc,
            }, ckpt_path)
            print(f"Saved best model -> {ckpt_path}")
    return ckpt_path


# ══════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data_root',
                   default=os.environ.get('HAN_DATA_ROOT', './HaN_datasetV3'))
    p.add_argument('--csv_path',     default='')
    p.add_argument('--ckpt_dir',     default='./han_output_ablation')
    p.add_argument('--epochs',       type=int, default=10)
    p.add_argument('--batch_size',   type=int, default=64)
    p.add_argument('--num_workers',  type=int, default=4)
    p.add_argument('--models', nargs='+',
                   default=['resnet50', 'densenet121',
                            'efficientnet_b0', 'mobilenet_v2'])
    p.add_argument('--results_csv', default='model_comparison.csv',
                   help='Filename written under --ckpt_dir.')
    args = p.parse_args()
    if not args.csv_path:
        args.csv_path = os.path.join(args.data_root, 'metadata.csv')
    return args


def main():
    args = parse_args()
    os.makedirs(args.ckpt_dir, exist_ok=True)
    print(f"Checkpoint directory: {args.ckpt_dir}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    df = pd.read_csv(args.csv_path)
    df["label"] = df["tumor"].map({"no": 0, "yes": 1})

    train_df = df[df["set"] == "train"]
    val_df   = df[df["set"] == "val"]
    test_df  = df[df["set"] == "test"]

    print(train_df["tumor"].value_counts())

    labels = train_df["tumor"].map({"no": 0, "yes": 1}).values
    class_weights_np = compute_class_weight(
        "balanced", classes=np.array([0, 1]), y=labels)
    class_weights = torch.tensor(class_weights_np,
                                 dtype=torch.float).to(device)
    print(f"Class weights: {class_weights}")

    train_tf, val_tf = make_transforms()
    train_dataset = TumorDataset(train_df, args.data_root, train_tf)
    val_dataset   = TumorDataset(val_df,   args.data_root, val_tf)
    test_dataset  = TumorDataset(test_df,  args.data_root, val_tf)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                              shuffle=True, num_workers=args.num_workers)
    val_loader   = DataLoader(val_dataset,   batch_size=args.batch_size,
                              shuffle=False, num_workers=args.num_workers)
    test_loader  = DataLoader(test_dataset,  batch_size=args.batch_size,
                              shuffle=False, num_workers=args.num_workers)

    results = []
    for model_name in args.models:
        ckpt_path = os.path.join(args.ckpt_dir, f"{model_name}_best.pth")

        if os.path.exists(ckpt_path):
            print(f"\nSkipping training for {model_name} (checkpoint exists)")
        else:
            print(f"\nNo checkpoint found. Training {model_name}")
            train_model(model_name, train_loader, val_loader, ckpt_path,
                        class_weights, device, args.epochs)

        checkpoint = torch.load(ckpt_path, weights_only=False, map_location=device)
        model = get_model(model_name, device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        print(f"\nTesting {model_name}")
        test_metrics = evaluate(model, test_loader, device)
        results.append({"model": model_name, **test_metrics})

    results_df = pd.DataFrame(results).sort_values(by="roc_auc",
                                                    ascending=False)
    print("\nFinal Comparison:")
    print(results_df.to_string(index=False))

    out_path = os.path.join(args.ckpt_dir, args.results_csv)
    results_df.to_csv(out_path, index=False)
    print(f"\nResults saved to: {out_path}")


if __name__ == '__main__':
    main()
