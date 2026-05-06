import os
import shutil
import random
import pandas as pd
import numpy as np
from PIL import Image
from tqdm import tqdm

# ==========================
# CONFIG
# ==========================
DATASET_ROOT = "data_2d"
OUTPUT_ROOT  = "HaN_datasetV2"
TRAIN_RATIO  = 0.8
VAL_RATIO    = 0.1
TEST_RATIO   = 0.1
SEED         = 42

# ==========================
# PATHS
# ==========================
SLICES_DIR = os.path.join(DATASET_ROOT, "slices")
MASKS_DIR  = os.path.join(DATASET_ROOT, "masks")

for split in ["train", "val", "test"]:
    os.makedirs(os.path.join(OUTPUT_ROOT, split, "images"), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_ROOT, split, "masks"),  exist_ok=True)

# ==========================
# GET VALID SLICE PAIRS
# ==========================
all_files   = sorted(os.listdir(SLICES_DIR))
valid_files = [f for f in all_files
               if os.path.exists(os.path.join(MASKS_DIR, f))]
print(f"Total valid slice pairs: {len(valid_files)}")

# ==========================
# EXTRACT VOLUME IDs
# Each filename looks like:  <volume_id>_slice_NNN.png
# Volume ID = everything before the LAST occurrence of "_slice_"
# ==========================
def get_volume_id(filename):
    """Return the volume identifier from a slice filename.
    
    Examples
    --------
    'MaastroHN1_HN1719_slice_095.png'
        → 'MaastroHN1_HN1719'
    'HN-CMC-50-TrainData_HN00149_20240712_Prospective_slice_144.png'
        → 'HN-CMC-50-TrainData_HN00149_20240712_Prospective'
    """
    name = os.path.splitext(filename)[0]   # strip .png / .jpg
    marker = "_slice_"
    idx = name.rfind(marker)               # last occurrence handles
    if idx == -1:                          # multi-underscore volume names
        return name                        # fallback: treat whole name as volume
    return name[:idx]

# Group slices by volume
from collections import defaultdict
volume_to_slices = defaultdict(list)
for f in valid_files:
    vid = get_volume_id(f)
    volume_to_slices[vid].append(f)

all_volumes = sorted(volume_to_slices.keys())
print(f"Total unique CT volumes: {len(all_volumes)}")

# ==========================
# SPLIT AT VOLUME LEVEL
# ==========================
random.seed(SEED)
random.shuffle(all_volumes)

n         = len(all_volumes)
train_end = int(TRAIN_RATIO * n)
val_end   = train_end + int(VAL_RATIO * n)

train_vols = set(all_volumes[:train_end])
val_vols   = set(all_volumes[train_end:val_end])
test_vols  = set(all_volumes[val_end:])

print(f"  Train volumes : {len(train_vols)}")
print(f"  Val   volumes : {len(val_vols)}")
print(f"  Test  volumes : {len(test_vols)}")

# Map every slice to its split
split_map = {}
for vid, slices in volume_to_slices.items():
    if   vid in train_vols: s = "train"
    elif vid in val_vols:   s = "val"
    else:                   s = "test"
    for f in slices:
        split_map[f] = s

# ==========================
# TUMOR CHECK
# ==========================
def has_tumor(mask_path):
    mask = np.array(Image.open(mask_path))
    return np.any(mask > 0)

# ==========================
# PROCESS + COPY + CSV
# ==========================
records = []
for fname in tqdm(valid_files, desc="Copying slices"):
    split    = split_map[fname]
    img_src  = os.path.join(SLICES_DIR, fname)
    mask_src = os.path.join(MASKS_DIR,  fname)
    shutil.copy2(img_src,  os.path.join(OUTPUT_ROOT, split, "images", fname))
    shutil.copy2(mask_src, os.path.join(OUTPUT_ROOT, split, "masks",  fname))
    records.append({
        "name":      fname,
        "set":       split,
        "tumor":     "yes" if has_tumor(mask_src) else "no",
        "volume_id": get_volume_id(fname),   # handy for grouping later
    })

# ==========================
# SAVE CSV
# ==========================
df = pd.DataFrame(records)
df.to_csv(os.path.join(OUTPUT_ROOT, "metadata.csv"), index=False)

# Summary
for split in ["train", "val", "test"]:
    sub = df[df["set"] == split]
    print(f"{split:5s}: {len(sub):6d} slices | "
          f"{sub['volume_id'].nunique():3d} volumes | "
          f"tumor={sub['tumor'].eq('yes').sum():5d}  "
          f"no-tumor={sub['tumor'].eq('no').sum():5d}")

print(f"\nDone! CSV → {os.path.join(OUTPUT_ROOT, 'metadata.csv')}")