# utils.py
"""
Utility helpers: metrics, saving/loading, simple profiler
"""

import time
import torch
import json
from pathlib import Path
import numpy as np
import os


def now_ms():
    return int(time.time() * 1000)


def save_checkpoint(model, optimizer, epoch, path: str, extra: dict = None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    d = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict()
    }
    if extra:
        d.update(extra)
    torch.save(d, str(path))


def load_checkpoint(path: str, model=None, optimizer=None, map_location='cpu'):
    d = torch.load(path, map_location=map_location)
    if model is not None:
        model.load_state_dict(d['model_state_dict'])
    if optimizer is not None and 'optimizer_state_dict' in d:
        optimizer.load_state_dict(d['optimizer_state_dict'])
    return d


def accuracy_top1(output, target):
    with torch.no_grad():
        pred = output.argmax(dim=1)
        correct = pred.eq(target).sum().item()
        total = target.size(0)
        return correct / total if total > 0 else 0.0


def write_json(obj, p):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, 'w') as f:
        json.dump(obj, f, indent=2)


def ensure_dir(p):
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p

# import os, re, glob, shutil

# img_dir = "/mnt/D_Drive/Study/MECHATRONICS_MASTER_DEGREE/Master_Thesis/Datasets/main_use/augmented_set.v1i.yolov8/valid/images"
# label_dir = "/mnt/D_Drive/Study/MECHATRONICS_MASTER_DEGREE/Master_Thesis/Datasets/main_use/augmented_set.v1i.yolov8/valid/labels"

# renamed, removed = 0, 0

# for img_path in glob.glob(f"{img_dir}/*.jpg"):
#     base = os.path.basename(img_path)
#     new_base = re.sub(r'_jpg(\.rf\.)', r'\1', base)  # Fix "_jpg.rf" pattern

#     # Rename if needed
#     if new_base != base:
#         old_label = os.path.join(label_dir, base.replace(".jpg", ".txt"))
#         new_label = os.path.join(label_dir, new_base.replace(".jpg", ".txt"))

#         # Rename image
#         new_img_path = os.path.join(img_dir, new_base)
#         os.rename(img_path, new_img_path)

#         # Rename label if it exists
#         if os.path.exists(old_label):
#             os.rename(old_label, new_label)
#         renamed += 1

#     # Check if the image is readable
#     import cv2
#     img = cv2.imread(os.path.join(img_dir, new_base))
#     if img is None or img.size == 0:
#         print(f"Removing corrupted image: {new_base}")
#         os.remove(os.path.join(img_dir, new_base))
#         lbl = os.path.join(label_dir, new_base.replace(".jpg", ".txt"))
#         if os.path.exists(lbl):
#             os.remove(lbl)
#         removed += 1

# print(f"✅ Renamed {renamed} images and labels")
# print(f"🧹 Removed {removed} corrupted image-label pairs")