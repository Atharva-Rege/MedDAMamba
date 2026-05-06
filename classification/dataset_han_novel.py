import os
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms

CT_MEAN = (0.2470, 0.2470, 0.2470)
CT_STD  = (0.2677, 0.2677, 0.2677)


def _make_transforms(split: str, img_size: int = 224) -> transforms.Compose:
    if split == 'train':
        return transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.3),
            transforms.RandomVerticalFlip(p=0.3),
            transforms.RandomRotation(
                degrees=5,
                interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(CT_MEAN, CT_STD),
        ])
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CT_MEAN, CT_STD),
    ])


LABEL_MAP = {'yes': 1, 'no': 0, True: 1, False: 0, 1: 1, 0: 0}


class HaNDataset(Dataset):
    def __init__(self, data_root, csv_path, split='train',
                 img_size=224, transform=None):
        super().__init__()
        self.data_root = data_root
        self.split     = split
        self.img_size  = img_size
        self.transform = transform or _make_transforms(split, img_size)

        df = pd.read_csv(csv_path)
        df.columns = [c.strip() for c in df.columns]
        self.df = df[df['set'].str.strip().str.lower() == split].reset_index(drop=True)

        if len(self.df) == 0:
            raise ValueError(f"No samples found for split='{split}' in {csv_path}")

        self.img_dir = os.path.join(data_root, split, 'images')
        self.labels  = [LABEL_MAP[v.strip().lower() if isinstance(v, str) else v]
                        for v in self.df['tumor']]

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row   = self.df.iloc[idx]
        fname = row['name'].strip()
        label = self.labels[idx]

        img = Image.open(os.path.join(self.img_dir, fname))
        if img.mode != 'RGB':
            img = img.convert('RGB')
        return self.transform(img), label

    @property
    def class_counts(self):
        return self.df['tumor'].value_counts().to_dict()

    @property
    def class_weights(self):
        counts = self.class_counts
        total  = sum(counts.values())
        w = [total / counts.get('no', 1), total / counts.get('yes', 1)]
        t = torch.tensor(w, dtype=torch.float)
        return t / t.sum() * 2

    def get_sample_weights(self):
        counts = self.class_counts
        w_no  = 1.0 / counts.get('no',  1)
        w_yes = 1.0 / counts.get('yes', 1)
        return [w_yes if lbl == 1 else w_no for lbl in self.labels]


def build_han_loaders(data_root, csv_path, batch_size=32, num_workers=2,
                      img_size=224, use_weighted_sampler=True):
    train_ds = HaNDataset(data_root, csv_path, split='train', img_size=img_size)
    val_ds   = HaNDataset(data_root, csv_path, split='val',   img_size=img_size)
    test_ds  = HaNDataset(data_root, csv_path, split='test',  img_size=img_size)

    if use_weighted_sampler:
        sample_weights = train_ds.get_sample_weights()
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(train_ds),
            replacement=True)
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, sampler=sampler,
            num_workers=num_workers, pin_memory=True, drop_last=True)
    else:
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=True, drop_last=True)

    def _eval_loader(ds):
        return DataLoader(ds, batch_size=batch_size, shuffle=False,
                          num_workers=num_workers, pin_memory=True, drop_last=False)

    return (train_loader, _eval_loader(val_ds), _eval_loader(test_ds),
            train_ds.class_weights)
