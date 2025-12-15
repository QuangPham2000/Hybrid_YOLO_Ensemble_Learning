# dataset.py
"""
Dataset utilities for solder-defect project.

Provides:
- SolderDatasetClassify: image-level labels (ImageFolder-like)
- SolderDatasetDetect: wrapper for YOLO-style dataset (labels in YOLO .txt format)
- CropsDataset: dataset for precomputed crops + meta file (meta: fname \t label)
"""

from pathlib import Path
from PIL import Image
from typing import List, Tuple, Optional
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
import torchvision.transforms as transforms
import os
import random
from collections import Counter
import shutil

def oversample_yolo_dataset(
    data_root,
    target_per_class=200,
    output_dir=None,
    logger=None
):
    """
    Create oversampled YOLO dataset by duplicating images with rare classes.
    
    Args:
        data_root: Path to original dataset (with train/images and train/labels)
        target_per_class: Minimum samples per class
        output_dir: Where to save balanced dataset
    
    Returns:
        Path to new balanced dataset
    """
    from pathlib import Path
    
    if output_dir is None:
        output_dir = f"{data_root}_balanced"
    
    output_dir = Path(output_dir)
    (output_dir / "train" / "images").mkdir(parents=True, exist_ok=True)
    (output_dir / "train" / "labels").mkdir(parents=True, exist_ok=True)
    
    # Step 1: Analyze class distribution
    train_labels_dir = Path(data_root) / "train" / "labels"
    train_images_dir = Path(data_root) / "train" / "images"
    
    class_to_images = {i: [] for i in range(6)}  # 6 classes
    
    for label_file in train_labels_dir.glob("*.txt"):
        # Read all classes in this image
        with open(label_file, 'r') as f:
            classes_in_image = set()
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls = int(parts[0])
                    classes_in_image.add(cls)
        
        # Map image to its classes
        img_file = train_images_dir / label_file.with_suffix('.jpg').name
        for cls in classes_in_image:
            class_to_images[cls].append(img_file)
    
    # Count images per class
    class_counts = {cls: len(imgs) for cls, imgs in class_to_images.items()}
    
    if logger:
        logger.info("📊 Original class distribution (images containing class):")
        for cls, count in class_counts.items():
            logger.info(f"   Class {cls}: {count} images")
    
    # Step 2: Determine how many copies needed
    max_count = max(class_counts.values())
    target_count = min(target_per_class, max_count)  # Don't oversample beyond majority
    
    copied_files = set()
    copy_counter = Counter()
    
    for cls in range(6):
        images_with_cls = class_to_images[cls]
        current_count = len(images_with_cls)
        
        if current_count >= target_count:
            # Copy once
            for img_file in images_with_cls:
                if img_file not in copied_files:
                    _copy_image_and_label(img_file, output_dir / "train", suffix="")
                    copied_files.add(img_file)
        else:
            # Oversample
            needed = target_count - current_count
            if logger:
                logger.info(f"🔄 Class {cls}: {current_count} → {target_count} (duplicating {needed})")
            
            # Copy originals
            for img_file in images_with_cls:
                if img_file not in copied_files:
                    _copy_image_and_label(img_file, output_dir / "train", suffix="")
                    copied_files.add(img_file)
            
            # Duplicate images with this class
            for i in range(needed):
                src_img = images_with_cls[i % len(images_with_cls)]
                copy_idx = copy_counter[src_img]
                copy_counter[src_img] += 1
                
                _copy_image_and_label(
                    src_img, 
                    output_dir / "train", 
                    suffix=f"_dup{copy_idx}"
                )
    
    # Copy val and test sets unchanged
    for split in ['valid', 'test']:
        if (Path(data_root) / split).exists():
            shutil.copytree(
                Path(data_root) / split,
                output_dir / split,
                dirs_exist_ok=True
            )
    
    # Create new data.yaml
    original_yaml = Path(data_root) / "data.yaml"
    new_yaml = output_dir / "data.yaml"
    
    with open(original_yaml, 'r') as f:
        yaml_content = f.read()
    
    # Update paths in yaml
    yaml_content = yaml_content.replace(str(data_root), str(output_dir))
    
    with open(new_yaml, 'w') as f:
        f.write(yaml_content)
    
    if logger:
        logger.info(f"✅ Balanced dataset created at {output_dir}")
        logger.info(f"   Total images: {len(copied_files) + sum(copy_counter.values())}")
    
    return str(new_yaml)

def _copy_image_and_label(img_path, output_dir, suffix=""):
    """Helper to copy image + label with optional suffix"""
    img_path = Path(img_path)
    label_path = img_path.parent.parent / "labels" / img_path.with_suffix('.txt').name
    
    # New filenames
    stem = img_path.stem
    new_img_name = f"{stem}{suffix}{img_path.suffix}"
    new_label_name = f"{stem}{suffix}.txt"
    
    # Copy
    shutil.copy(img_path, output_dir / "images" / new_img_name)
    if label_path.exists():
        shutil.copy(label_path, output_dir / "labels" / new_label_name)

def default_transforms(img_size: int = 640):
    train_tfms = T.Compose([
        T.Resize((img_size, img_size)),
        T.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
        # T.RandomHorizontalFlip(),
        # T.RandomVerticalFlip(),
        T.ColorJitter(0.2, 0.2, 0.2, 0.1),
        T.RandomAffine(degrees=10, translate=(0.05, 0.05)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return train_tfms


class SolderDatasetClassify(Dataset):
    """
    Image-level classification dataset. Directory structure:
      root/train/<class_name>/*.jpg
      root/val/<class_name>/*.jpg
    """
    def __init__(self, root: str, split: str = 'train', img_size: int = 640, transform=None):
        rootp = Path(root) / split
        assert rootp.exists(), f"{rootp} not found"
        self.samples = []
        self.class_to_idx = {}
        classes = sorted([d.name for d in rootp.iterdir() if d.is_dir()])
        for i, c in enumerate(classes):
            self.class_to_idx[c] = i
            dpath = rootp / c
            for p in dpath.iterdir():
                if p.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp'):
                    self.samples.append((str(p), i))
        self.img_size = img_size
        self.transform = transform or default_transforms(img_size)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        p, label = self.samples[idx]
        img = Image.open(p).convert('RGB')
        img = self.transform(img)
        return img, torch.tensor(label, dtype=torch.long)


class SolderDatasetDetect(Dataset):
    """
    Dataset loader for detection training in YOLO format.
    Expects:
      images/train/*.jpg
      labels/train/*.txt  (same filename, YOLO format: class x_center y_center w h normalized)
    Note: This class returns PIL images and raw label strings. Actual conversion
    to model-ready tensors should be handled by the training pipeline or YOLO library.
    """
    def __init__(self, root: str, split: str = 'train'):
        self.img_dir = Path(root) / split / 'images'
        self.label_dir = Path(root) / split / 'labels'
        assert self.img_dir.exists(), f"{self.img_dir} not found"
        assert self.label_dir.exists(), f"{self.label_dir} not found"
        self.images = sorted([p for p in self.img_dir.iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png')])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_p = self.images[idx]
        lbl_p = self.label_dir / img_p.with_suffix('.txt').name
        img = Image.open(img_p).convert('RGB')
        labels = []
        if lbl_p.exists():
            with open(lbl_p, 'r') as f:
                for ln in f:
                    parts = ln.strip().split()
                    if len(parts) >= 5:
                        cls = int(parts[0])
                        parts = [float(x) for x in parts[1:5]]  # x_center, y_center, w, h (normalized)
                        labels.append((cls, parts))
        return img, labels, str(img_p)

class InMemoryCropsDataset(torch.utils.data.Dataset):
    """
    Wrap tensor crops + labels in-memory for DataLoader.
    crops_tensor: torch.Tensor [N,3,H,W] (already normalized if needed)
    labels_list: list[int] length N
    """
    def __init__(self, crops_tensor: torch.Tensor, labels_list: List[int], transform=None):
        assert crops_tensor is not None
        assert len(crops_tensor) == len(labels_list)
        self.crops = crops_tensor
        self.labels = torch.tensor(labels_list, dtype=torch.long)
        self.transform = transform  # optional additional transforms (on tensors)

    def __len__(self):
        return self.crops.size(0)

    def __getitem__(self, idx):
        x = self.crops[idx]
        y = self.labels[idx]
        if self.transform:
            x = self.transform(x)
        return x, y
    
class CropsDataset(Dataset):
    """
    Load precomputed crops. meta_file format: filename \t label \n
    """
    def __init__(self, crops_dir: str, meta_file: str, img_size: int = 640, transform=None):
        self.crops_dir = Path(crops_dir)
        assert self.crops_dir.exists(), f"{self.crops_dir} not found"
        self.meta = []
        with open(meta_file, 'r') as f:
            for ln in f:
                if not ln.strip(): continue
                parts = ln.strip().split('\t')
                # Expect: filename \t label
                if len(parts) < 2: continue
                fname = parts[0]; label = int(parts[1])
                self.meta.append((fname, label))
        self.img_size = img_size
        self.transform = transform or default_transforms(img_size)

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, idx):
        fname, label = self.meta[idx]
        p = self.crops_dir / fname
        img = Image.open(p).convert('RGB')
        img = self.transform(img)
        return img, torch.tensor(label, dtype=torch.long)

class CropFolderDataset(Dataset):
    def __init__(self, root, split='train', val_split=0.1, img_size=224):
        self.root = Path(root)
        with open(self.root / "meta.txt", "r") as f:
            lines = [l.strip().split("\t") for l in f.readlines()]
        random.shuffle(lines)
        split_idx = int(len(lines) * (1 - val_split))
        if split == 'train':
            lines = lines[:split_idx]
        else:
            lines = lines[split_idx:]
        self.samples = lines
        self.img_size = img_size
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        fname, label = self.samples[idx]
        img = Image.open(self.root / fname).convert("RGB")
        img = self.transform(img)
        return img, torch.tensor(int(label), dtype=torch.long)
    