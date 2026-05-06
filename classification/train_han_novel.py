import os, sys, argparse, time, random, copy, datetime
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.amp import autocast
from torch.utils.tensorboard import SummaryWriter

from timm.loss import SoftTargetCrossEntropy
from timm.data import Mixup
from torchvision import transforms as T

from sklearn.metrics import (accuracy_score, roc_auc_score, f1_score,
                              precision_score, recall_score,
                              confusion_matrix, matthews_corrcoef)

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from config import get_config
from models import build_model
from dataset_han_novel import build_han_loaders
from utils.utils import NativeScalerWithGradNormCount


# ══════════════════════════════════════════════════════════════════════════
# Args
# ══════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data_root',  default=os.environ.get('HAN_DATA_ROOT', './HaN_datasetV3'))
    p.add_argument('--csv_path',   default='')
    p.add_argument('--pretrained', default='')
    p.add_argument('--output',     default='./han_output_novel')
    p.add_argument('--cfg',        default='')
    p.add_argument('--model_variant', default='tiny',
                   choices=['tiny', 'base'])
    p.add_argument('--epochs',          type=int,   default=50)
    p.add_argument('--batch_size',      type=int,   default=32)
    p.add_argument('--lr',              type=float, default=5e-5)
    p.add_argument('--min_lr',          type=float, default=1e-6)
    p.add_argument('--warmup_lr',       type=float, default=1e-7)
    p.add_argument('--warmup_epochs',   type=int,   default=5)
    p.add_argument('--freeze_backbone_epochs', type=int, default=3)
    p.add_argument('--weight_decay',    type=float, default=0.05)
    p.add_argument('--layer_decay',     type=float, default=0.75)
    p.add_argument('--ema_decay',       type=float, default=0.999)
    p.add_argument('--seed',            type=int,   default=42)
    p.add_argument('--num_workers',     type=int,   default=2)
    p.add_argument('--img_size',        type=int,   default=224)
    p.add_argument('--num_classes',     type=int,   default=2)
    p.add_argument('--clip_grad',       type=float, default=5.0)
    p.add_argument('--accumulation_steps', type=int, default=1)
    p.add_argument('--mesa',            type=float, default=0.5)
    p.add_argument('--mixup',           type=float, default=0.0)
    p.add_argument('--cutmix',          type=float, default=0.0)
    p.add_argument('--label_smoothing', type=float, default=0.1)
    p.add_argument('--focal_gamma',     type=float, default=2.0)
    # [N2] Fourier amplitude swap
    p.add_argument('--fourier_swap_p',     type=float, default=0.5)
    p.add_argument('--fourier_swap_alpha', type=float, default=0.2)
    p.add_argument('--eval_only',   action='store_true')
    p.add_argument('--resume',      default='')
    # Compat args for get_config
    p.add_argument('--opts',        default=None, nargs='+')
    p.add_argument('--zip',         action='store_true')
    p.add_argument('--cache_mode',  default='no')
    p.add_argument('--use_checkpoint', action='store_true')
    p.add_argument('--disable_amp', action='store_true')
    p.add_argument('--tag',         default='han_finetune_novel')
    p.add_argument('--eval',        action='store_true')
    p.add_argument('--throughput',  action='store_true')
    p.add_argument('--fused_layernorm', action='store_true')
    p.add_argument('--optim',       default=None)
    p.add_argument('--data_path',   default='')
    p.add_argument('--memory_limit_rate', type=float, default=-1)
    p.add_argument('--ddp',         default='torch')
    p.add_argument('--model_ema',   default=True)
    p.add_argument('--model_ema_decay',     type=float, default=0.999)
    p.add_argument('--model_ema_force_cpu', default=False)
    p.add_argument('--enable_preload',     action='store_true')
    p.add_argument('--enable_persistance', action='store_true')
    args = p.parse_args()
    if not args.csv_path:
        args.csv_path = os.path.join(args.data_root, 'metadata.csv')
    return args


# ══════════════════════════════════════════════════════════════════════════
# [I3] Focal Loss
# ══════════════════════════════════════════════════════════════════════════

class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma: float = 2.0,
                 label_smoothing: float = 0.0):
        super().__init__()
        self.gamma           = gamma
        self.weight          = weight
        self.label_smoothing = label_smoothing

    def forward(self, inputs, targets):
        ce = F.cross_entropy(inputs, targets,
                             weight=self.weight,
                             label_smoothing=self.label_smoothing,
                             reduction='none')
        if self.gamma == 0.0:
            return ce.mean()
        pt = torch.exp(-ce)
        focal = (1.0 - pt) ** self.gamma * ce
        return focal.mean()


# ══════════════════════════════════════════════════════════════════════════
# [N1] MedHead — MedMamba-inspired SS-Conv hybrid classification head
# ══════════════════════════════════════════════════════════════════════════

class MedHead(nn.Module):
    def __init__(self, in_features: int, num_classes: int,
                 ssm_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        self.norm    = nn.LayerNorm(in_features)
        self.conv    = nn.Conv1d(in_features, ssm_dim, kernel_size=3,
                                 padding=1, groups=min(in_features, ssm_dim))
        self.act     = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(ssm_dim, num_classes)
        nn.init.trunc_normal_(self.fc.weight, std=0.02)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            x = x.mean(dim=[2, 3])
        x = self.norm(x)
        x = x.unsqueeze(-1)
        x = self.conv(x).squeeze(-1)
        x = self.act(x)
        x = self.dropout(x)
        return self.fc(x)


# ══════════════════════════════════════════════════════════════════════════
# [N2] FourierAmplitudeSwap
# ══════════════════════════════════════════════════════════════════════════

class FourierAmplitudeSwap:
    def __init__(self, p: float = 0.5, alpha: float = 0.2):
        self.p = p; self.alpha = alpha

    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        if self.p <= 0 or torch.rand(1).item() > self.p or images.size(0) < 2:
            return images
        B = images.size(0)
        perm = torch.randperm(B, device=images.device)
        for i in range(B):
            if perm[i] == i:
                perm[i] = (i + 1) % B
        fft_src = torch.fft.fft2(images)
        fft_tgt = torch.fft.fft2(images[perm])
        amp_src = fft_src.abs() + 1e-8
        amp_tgt = fft_tgt.abs() + 1e-8
        mixed   = (1 - self.alpha) * amp_src + self.alpha * amp_tgt
        phase   = fft_src / amp_src
        return torch.fft.ifft2(mixed * phase).real.clamp(
            images.min(), images.max())


# ══════════════════════════════════════════════════════════════════════════
# [N3] BayTTA — Bayesian Test-Time Augmentation
# ══════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def evaluate_with_baytta(model, loader, device, n_aug: int = 16):
    model.eval()
    tta = T.Compose([
        T.RandomHorizontalFlip(p=0.5),
        T.RandomVerticalFlip(p=0.5),
        T.RandomRotation(degrees=10),
        T.RandomAffine(degrees=0, translate=(0.05, 0.05)),
    ])
    all_probs, all_labels = [], []
    for images, labels in loader:
        images = images.to(device)
        aug_preds = []
        for _ in range(n_aug):
            aug_imgs = torch.stack(
                [tta(img.cpu()) for img in images]).to(device)
            with autocast(device_type='cuda'):
                p = torch.softmax(model(aug_imgs), dim=1)[:, 1]
            aug_preds.append(p.cpu())
        preds_stack = torch.stack(aug_preds)
        p_c     = preds_stack.clamp(1e-6, 1 - 1e-6)
        entropy = -(p_c * p_c.log() + (1 - p_c) * (1 - p_c).log())
        weights = torch.softmax(-entropy, dim=0)
        all_probs.extend((preds_stack * weights).sum(0).numpy())
        all_labels.extend(labels.numpy())
    return all_probs, all_labels


# ══════════════════════════════════════════════════════════════════════════
# EMA
# ══════════════════════════════════════════════════════════════════════════

class EMA:
    def __init__(self, model, decay: float = 0.999):
        self.decay     = decay
        self.ema_model = copy.deepcopy(model)
        self.ema_model.eval()
        self.shadow    = {k: v.clone().float()
                          for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            self.shadow[k].mul_(self.decay).add_(v.float(), alpha=1 - self.decay)

    def sync_ema_model(self):
        dev = next(self.ema_model.parameters()).device
        self.ema_model.load_state_dict(
            {k: v.to(dev) for k, v in self.shadow.items()})

    def apply_to(self, model):
        dev = next(model.parameters()).device
        model.load_state_dict({k: v.to(dev) for k, v in self.shadow.items()})


# ══════════════════════════════════════════════════════════════════════════
# Layer-wise LR decay
# ══════════════════════════════════════════════════════════════════════════

def _no_decay(name, param, skip_list=frozenset()):
    if len(param.shape) == 1:
        return True
    if name.endswith('.bias'):
        return True
    if name in skip_list:
        return True
    return False


def get_layer_id(name, num_backbone_layers):
    if any(k in name for k in ('patch_embed', 'stem')):
        return 0
    if 'stages.' in name:
        parts = name.split('.')
        for i, p in enumerate(parts):
            if p == 'stages' and i + 1 < len(parts):
                try:
                    return int(parts[i + 1]) + 1
                except ValueError:
                    pass
    if name.startswith('norm') and len(name) > 4 and name[4].isdigit():
        return int(name[4])
    return num_backbone_layers


def build_layer_decay_optimizer(model, args):
    num_layers = 5
    skip_list = model.no_weight_decay() if hasattr(model, 'no_weight_decay') else set()
    head_param_ids = {id(p) for p in model.head.parameters()}

    from collections import defaultdict
    groups = defaultdict(list)

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if id(param) in head_param_ids:
            key = ('head', _no_decay(name, param, skip_list))
        else:
            lid = get_layer_id(name, num_layers)
            key = (lid, _no_decay(name, param, skip_list))
        groups[key].append((name, param))

    param_groups = []
    scales = {}
    for (lid, no_wd), named_params in groups.items():
        params = [p for _, p in named_params]
        if lid == 'head':
            lr = args.lr * 10
            wd = 0.0 if no_wd else args.weight_decay
        else:
            scale = args.layer_decay ** (num_layers - lid)
            lr = args.lr * scale
            wd = 0.0 if no_wd else args.weight_decay
            scales[lid] = scale
        param_groups.append({
            'params':       params,
            'lr':           lr,
            'weight_decay': wd,
            'layer_id':     lid,
            'no_decay':     no_wd,
        })

    optimizer = optim.AdamW(param_groups, eps=1e-8, betas=(0.9, 0.999))
    print(f'[Optimizer] Layer-decay={args.layer_decay}  groups={len(param_groups)}')
    for lid in sorted(set(scales)):
        print(f'  Layer {lid}: lr={args.lr * scales[lid]:.2e}')
    print(f'  Head:    lr={args.lr * 10:.2e}')
    return optimizer


def update_lr_llrd(optimizer, epoch, batch_idx, num_steps, total_epochs,
                   base_lr, min_lr, warmup_epochs, warmup_lr, layer_decay,
                   accum_steps=1):
    current_step = (epoch * num_steps + batch_idx) // accum_steps
    total_steps  = (total_epochs * num_steps) // accum_steps
    warmup_steps = (warmup_epochs * num_steps) // accum_steps

    if current_step < warmup_steps:
        scale = current_step / max(warmup_steps, 1)
        sched_lr = warmup_lr + (base_lr - warmup_lr) * scale
    else:
        progress = (current_step - warmup_steps) / max(total_steps - warmup_steps, 1)
        sched_lr = min_lr + 0.5 * (base_lr - min_lr) * (1 + np.cos(np.pi * progress))

    num_layers = 5
    for pg in optimizer.param_groups:
        lid = pg.get('layer_id', num_layers)
        if lid == 'head':
            pg['lr'] = min(sched_lr * 10, base_lr * 10)
        else:
            scale = layer_decay ** (num_layers - lid)
            pg['lr'] = max(sched_lr * scale, min_lr * scale)
    return sched_lr


# ══════════════════════════════════════════════════════════════════════════
# Model — NOVELTIES: replace head with MedHead
# ══════════════════════════════════════════════════════════════════════════

def build_han_model(cfg_path, pretrained_path, num_classes=2,
                    use_checkpoint=False):
    import types
    fake_args = types.SimpleNamespace(
        cfg=cfg_path, opts=None, batch_size=None, data_path='',
        zip=False, cache_mode='no', pretrained='', resume='',
        accumulation_steps=None, use_checkpoint=use_checkpoint,
        disable_amp=False, output='/tmp', tag='han', eval=False,
        throughput=False, fused_layernorm=False, optim=None,
        ddp='torch', enable_persistance=False,
    )
    config = get_config(fake_args)
    config.defrost()
    config.MODEL.NUM_CLASSES = 1000
    if use_checkpoint:
        config.TRAIN.USE_CHECKPOINT = True
    config.freeze()
    model = build_model(config)

    if pretrained_path and os.path.isfile(pretrained_path):
        sd = torch.load(pretrained_path, map_location='cpu', weights_only=False)
        if 'model' in sd:
            sd = sd['model']
        missing, unexpected = model.load_state_dict(sd, strict=True)
        print(f'[Pretrained] missing={len(missing)}  unexpected={len(unexpected)}')
    else:
        print('[WARNING] No pretrained checkpoint — training from scratch')

    in_features = model.head.fc.in_features
    model.head  = MedHead(in_features=in_features, num_classes=num_classes,
                          ssm_dim=128, dropout=0.2)
    print(f'[N1] MedHead: GAP→LN→dw-Conv1d→GELU→Dropout→Linear({in_features}→128→{num_classes})')
    return model


_soft_criterion = SoftTargetCrossEntropy()


# ══════════════════════════════════════════════════════════════════════════
# Train one epoch
# ══════════════════════════════════════════════════════════════════════════

def train_one_epoch(model, loader, criterion, optimizer, loss_scaler,
                    device, epoch, total_epochs, args, ema=None,
                    mixup_fn=None, mesa=-1.0, fourier_aug=None):
    model.train()
    num_steps  = len(loader)
    total_loss = 0.
    correct = 0
    total = 0

    for idx, (images, labels) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if fourier_aug is not None:
            images = fourier_aug(images)

        if mixup_fn is not None:
            images, labels = mixup_fn(images, labels)

        with autocast(device_type='cuda'):
            outputs = model(images)
            loss    = criterion(outputs, labels)
            if mesa > 0.0:
                with torch.inference_mode():
                    ema_out = ema.ema_model(images).detach()
                ema_out  = ema_out.softmax(dim=-1)
                ema_loss = _soft_criterion(outputs, ema_out) * mesa
                loss     = loss + ema_loss

        loss = loss / args.accumulation_steps
        update_grad = (idx + 1) % args.accumulation_steps == 0
        loss_scaler(loss, optimizer,
                    clip_grad=args.clip_grad,
                    parameters=model.parameters(),
                    update_grad=update_grad)

        if update_grad:
            optimizer.zero_grad()
            update_lr_llrd(
                optimizer, epoch, idx, num_steps, total_epochs,
                args.lr, args.min_lr, args.warmup_epochs, args.warmup_lr,
                args.layer_decay, args.accumulation_steps)
            if ema is not None:
                ema.update(model)

        if mixup_fn is None:
            total_loss += loss.item() * args.accumulation_steps * images.size(0)
            preds       = outputs.argmax(1)
            correct    += (preds == labels).sum().item()
            total      += images.size(0)

    if total > 0:
        return total_loss / total, 100. * correct / total
    return total_loss / len(loader), 0.0


# ══════════════════════════════════════════════════════════════════════════
# Evaluate (deterministic)
# ══════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0., 0, 0
    all_probs, all_preds, all_labels = [], [], []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with autocast(device_type='cuda'):
            logits = model(images)
            loss   = criterion(logits, labels)
        probs = torch.softmax(logits, dim=1)[:, 1]
        preds = logits.argmax(1)
        total_loss += loss.item() * images.size(0)
        correct    += (preds == labels).sum().item()
        total      += images.size(0)
        all_probs.extend(probs.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    return (total_loss / total, 100. * correct / total,
            all_probs, all_preds, all_labels)


def compute_metrics(labels, preds, probs, split='test'):
    labels = np.array(labels); preds = np.array(preds); probs = np.array(probs)
    acc  = accuracy_score(labels, preds) * 100
    auc  = roc_auc_score(labels, probs) if len(np.unique(labels)) > 1 else float('nan')
    f1   = f1_score(labels, preds, zero_division=0)
    prec = precision_score(labels, preds, zero_division=0)
    rec  = recall_score(labels, preds, zero_division=0)
    mcc  = matthews_corrcoef(labels, preds)
    cm   = confusion_matrix(labels, preds)
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    spec = tn / (tn + fp) if (tn + fp) > 0 else float('nan')
    metrics = dict(accuracy=acc, auc_roc=auc, f1=f1,
                   precision=prec, recall_sensitivity=rec,
                   specificity=spec, mcc=mcc)
    sep = '=' * 55
    print(f'\n{sep}')
    print(f'  {split.upper()} RESULTS')
    print(sep)
    for k, v in metrics.items():
        unit = '%' if k == 'accuracy' else ''
        print(f'  {k:<22}: {v:.4f}{unit}')
    print(f'\n  Confusion Matrix (rows=true, cols=pred):')
    print(f'    {cm}')
    print(f'  TP={tp}  TN={tn}  FP={fp}  FN={fn}')
    print(sep + '\n')
    return metrics, cm


# ══════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════

def main():
    args = parse_args()

    variant_cfgs = {
        'tiny': os.path.join(_THIS_DIR, 'configs/damamba_tiny_han.yaml'),
        'base': os.path.join(_THIS_DIR, 'configs/damamba_base_han.yaml'),
    }
    if not args.cfg:
        args.cfg = variant_cfgs[args.model_variant]

    os.makedirs(args.output, exist_ok=True)

    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    torch.backends.cudnn.benchmark     = False
    torch.backends.cudnn.deterministic = True

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}  |  Model: DAMamba-{args.model_variant.upper()} + Novelties')

    train_loader, val_loader, test_loader, class_weights = build_han_loaders(
        args.data_root, args.csv_path,
        batch_size=args.batch_size, num_workers=args.num_workers,
        img_size=args.img_size)
    print(f'Train={len(train_loader)} Val={len(val_loader)} Test={len(test_loader)} batches')

    fourier_aug = None
    if args.fourier_swap_p > 0:
        fourier_aug = FourierAmplitudeSwap(p=args.fourier_swap_p,
                                           alpha=args.fourier_swap_alpha)
        print(f'[N2] FourierAmplitudeSwap p={args.fourier_swap_p} alpha={args.fourier_swap_alpha}')

    mixup_fn = None
    if args.mixup > 0 or args.cutmix > 0:
        mixup_fn = Mixup(mixup_alpha=args.mixup, cutmix_alpha=args.cutmix,
                         cutmix_minmax=None, prob=1.0, switch_prob=0.5,
                         mode='batch', label_smoothing=args.label_smoothing,
                         num_classes=args.num_classes)

    if mixup_fn is not None:
        criterion_train = SoftTargetCrossEntropy()
    else:
        criterion_train = FocalLoss(
            weight=class_weights.to(device),
            gamma=args.focal_gamma,
            label_smoothing=args.label_smoothing)
    criterion_val = nn.CrossEntropyLoss()

    model = build_han_model(args.cfg, args.pretrained, args.num_classes,
                            use_checkpoint=args.use_checkpoint)
    model = model.to(device)

    start_epoch = 0
    best_val_f1, best_val_f1_ema = 0.0, 0.0
    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model'])
        start_epoch      = ckpt.get('epoch', 0) + 1
        best_val_f1      = ckpt.get('best_val_f1', 0.)
        best_val_f1_ema  = ckpt.get('best_val_f1_ema', 0.)
        print(f'Resumed from epoch {start_epoch}')

    ema = EMA(model, decay=args.ema_decay)
    optimizer = build_layer_decay_optimizer(model, args)
    loss_scaler = NativeScalerWithGradNormCount()

    writer = SummaryWriter(os.path.join(args.output, 'tensorboard'))
    log_f  = open(os.path.join(args.output, 'train_log.txt'), 'a')
    def log(msg): print(msg); log_f.write(msg + '\n'); log_f.flush()

    if args.eval_only:
        _, _, probs, preds, labels = evaluate(model, test_loader,
                                              criterion_val, device)
        compute_metrics(labels, preds, probs, split='test')
        return

    head_ids        = {id(p) for p in model.head.parameters()}
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]

    log(f'DAMamba-{args.model_variant.upper()} + Novelties | epochs={args.epochs} | '
        f'lr={args.lr:.1e} | layer_decay={args.layer_decay} | '
        f'focal={args.focal_gamma} | MESA={args.mesa}@60% | '
        f'FA-p={args.fourier_swap_p}')
    start_time = time.time()

    for epoch in range(start_epoch, args.epochs):

        if epoch < args.freeze_backbone_epochs:
            for p in backbone_params: p.requires_grad_(False)
            if epoch == 0:
                log(f'Backbone frozen epochs 0-{args.freeze_backbone_epochs-1}')
        else:
            for p in backbone_params: p.requires_grad_(True)
            if epoch == args.freeze_backbone_epochs:
                log(f'Backbone unfrozen at epoch {epoch}')

        mesa = args.mesa if epoch >= int(0.60 * args.epochs) else -1.0

        if mesa > 0.0:
            ema.sync_ema_model()

        t_loss, t_acc = train_one_epoch(
            model, train_loader, criterion_train, optimizer, loss_scaler,
            device, epoch, args.epochs, args,
            ema=ema, mixup_fn=mixup_fn, mesa=mesa,
            fourier_aug=fourier_aug)

        v_loss, v_acc, v_probs, v_preds, v_labels = evaluate(
            model, val_loader, criterion_val, device)
        v_f1 = f1_score(v_labels, v_preds, zero_division=0)

        ema.sync_ema_model()
        ema_eval = copy.deepcopy(model)
        ema.apply_to(ema_eval)
        _, v_acc_ema, ve_probs, ve_preds, ve_labels = evaluate(
            ema_eval, val_loader, criterion_val, device)
        v_f1_ema = f1_score(ve_labels, ve_preds, zero_division=0)
        del ema_eval

        cur_lr = optimizer.param_groups[-1]['lr'] / 10
        log(f'Epoch [{epoch+1:03d}/{args.epochs}] '
            f'LR={cur_lr:.2e} mesa={mesa:.1f} '
            f'train={t_loss:.4f}/{t_acc:.1f}% '
            f'val={v_loss:.4f}/{v_acc:.1f}%(F1={v_f1:.4f}) '
            f'ema={v_acc_ema:.1f}%(F1={v_f1_ema:.4f})')

        for tag, val in [('Loss/train', t_loss), ('Loss/val', v_loss),
                         ('Acc/train', t_acc), ('Acc/val', v_acc),
                         ('F1/val', v_f1), ('F1/val_ema', v_f1_ema),
                         ('Acc/val_ema', v_acc_ema), ('LR', cur_lr)]:
            writer.add_scalar(tag, val, epoch)

        ckpt = dict(epoch=epoch, model=model.state_dict(),
                    optimizer=optimizer.state_dict(),
                    loss_scaler=loss_scaler.state_dict(),
                    best_val_f1=best_val_f1,
                    best_val_f1_ema=best_val_f1_ema,
                    ema_shadow=ema.shadow)
        torch.save(ckpt, os.path.join(args.output, 'latest_ckpt.pth'))

        if v_f1 > best_val_f1:
            best_val_f1 = v_f1
            torch.save(ckpt, os.path.join(args.output, 'best_ckpt.pth'))
            log(f'  ✓ Best model  val_F1={best_val_f1:.4f}')

        if v_f1_ema > best_val_f1_ema:
            best_val_f1_ema = v_f1_ema
            torch.save(ckpt, os.path.join(args.output, 'best_ckpt_ema.pth'))
            log(f'  ✓ Best EMA    val_F1={best_val_f1_ema:.4f}')

    log(f'Done in {str(datetime.timedelta(seconds=int(time.time()-start_time)))} | '
        f'best_F1={best_val_f1:.4f}  best_EMA_F1={best_val_f1_ema:.4f}')
    writer.close(); log_f.close()


if __name__ == '__main__':
    main()
