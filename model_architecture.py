# model_architecture.py
"""
Model wrappers:
- DetectorWrapper: optional ultralytics YOLO wrapper for inference (and basic predict parsing)
- ViTClassifier: timm-based classifier
- TwoStagePipeline: ties detector + vit for inference / batch processing

Notes:
- ultralytics import is optional. If not installed, DetectorWrapper.load will raise.
- timm is required for ViT; if not available, user can switch to torchvision models (ResNet18).
"""

from typing import List, Optional, Dict, Any, Union
import torch
import torch.nn as nn
from torch.nn import CrossEntropyLoss
import numpy as np
import time
import json
import csv
from datetime import datetime
import random
import os
from pathlib import Path
import torch
import numpy as np
import cv2
from tqdm import tqdm
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
import torch.nn.functional as F

from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
from collections import Counter
from torch.utils.data import WeightedRandomSampler
import torchvision.transforms as T
from utils import save_checkpoint, ensure_dir

YOLO_CLASS_NAMES = {
    0: 'component',
    1: 'solder',
}

class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.alpha = alpha  # class weights
        self.gamma = gamma
    
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, weight=self.alpha, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()

def calculate_iou(box1, box2):
    """Calculate IoU between two boxes [x1, y1, x2, y2]."""
    x1_min, y1_min, x1_max, y1_max = box1
    x2_min, y2_min, x2_max, y2_max = box2
    
    # Intersection
    inter_x_min = max(x1_min, x2_min)
    inter_y_min = max(y1_min, y2_min)
    inter_x_max = min(x1_max, x2_max)
    inter_y_max = min(y1_max, y2_max)
    
    inter_area = max(0, inter_x_max - inter_x_min) * max(0, inter_y_max - inter_y_min)
    
    # Union
    box1_area = (x1_max - x1_min) * (y1_max - y1_min)
    box2_area = (x2_max - x2_min) * (y2_max - y2_min)
    union_area = box1_area + box2_area - inter_area
    
    return inter_area / union_area if union_area > 0 else 0

def oversample_minority_classes(crops_tensor, crop_classes, target_per_class=50, augment_func=None, logger=None):
    """
    Oversample minority classes by duplicating + augmenting them.
    
    Args:
        crops_tensor: [N, 3, H, W] tensor of crops
        crop_classes: list of labels
        target_per_class: minimum samples per class (default 50)
        augment_func: optional augmentation function
    
    Returns:
        oversampled_crops, oversampled_labels
    """
    from collections import Counter
    import torchvision.transforms as T
    
    class_counts = Counter(crop_classes)
    oversampled_crops = []
    oversampled_labels = []
    
    # Default augmentation for oversampling
    if augment_func is None:
        augment_func = T.Compose([
            # T.RandomHorizontalFlip(p=0.5),
            # T.RandomVerticalFlip(p=0.5),
            T.RandomApply([T.ColorJitter(0.3, 0.3, 0.3, 0.1)], p=0.5),
            T.RandomApply([T.GaussianBlur(3, sigma=(0.1, 2.0))], p=0.3),
            T.RandomRotation(degrees=15),
        ])
    
    for cls_id in range(max(crop_classes) + 1):
        # Get all crops of this class
        cls_indices = [i for i, c in enumerate(crop_classes) if c == cls_id]
        cls_crops = [crops_tensor[i] for i in cls_indices]
        
        if len(cls_crops) == 0:
            continue
        
        # Add original crops
        oversampled_crops.extend(cls_crops)
        oversampled_labels.extend([cls_id] * len(cls_crops))
        
        # If minority class, oversample
        if len(cls_crops) < target_per_class:
            needed = target_per_class - len(cls_crops)
            logger.info(f"🔄 Class {cls_id}: {len(cls_crops)} samples → oversampling {needed} more")
            
            for _ in range(needed):
                # Randomly pick a crop from this class
                src_crop = cls_crops[np.random.randint(0, len(cls_crops))]
                # Apply augmentation
                aug_crop = augment_func(src_crop)
                oversampled_crops.append(aug_crop)
                oversampled_labels.append(cls_id)
    
    logger.info(f"✅ Oversampling complete: {len(crop_classes)} → {len(oversampled_labels)} samples")
    return torch.stack(oversampled_crops), oversampled_labels

def extract_mixed_crops_for_training(
    detector,
    image_paths,
    crop_size=224,
    yolo_ratio=0.4,  # 40% YOLO crops, 60% GT crops
    yolo_conf_thresh=0.3,  # High confidence for quality
    normalize=True,
    logger=None
):
    """
    Generate mixed training crops combining YOLO detections and GT labels.
    
    Strategy:
    - YOLO crops: Simulate real-world detection variance (bbox noise, confidence filtering)
    - GT crops: Pure ground truth for stable learning
    - Mix ratio: Configurable (default 40% YOLO, 60% GT)
    
    Args:
        detector: DetectorWrapper instance
        image_paths: List of training image paths
        crop_size: Output crop size (224 for MobileNet)
        yolo_ratio: Proportion of YOLO crops (0.3-0.5 recommended)
        yolo_conf_thresh: Minimum confidence for YOLO crops (0.6-0.7 recommended)
        normalize: Apply ImageNet normalization
        logger: Logger instance
    
    Returns:
        mixed_crops_tensor, mixed_labels
    """
    import torchvision.transforms as T
    
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    
    # Base transform
    base_transform = T.Compose([
        T.ToTensor(),
        T.Resize((crop_size, crop_size), antialias=True),
    ])
    
    # Medium augmentation (balanced between light and heavy)
    aug_transform = T.Compose([
        # T.RandomHorizontalFlip(p=0.5),
        # T.RandomVerticalFlip(p=0.4),
        # T.RandomApply([T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.08)], p=0.5),
        # T.RandomApply([T.GaussianBlur(3, sigma=(0.1, 1.5))], p=0.3),
        # T.RandomRotation(degrees=10),
        # T.RandomAdjustSharpness(sharpness_factor=1.5, p=0.25),
        T.Normalize(mean=mean, std=std) if normalize else T.Lambda(lambda x: x),
    ])
    
    if logger:
        logger.info(f"🔄 Extracting mixed crops (YOLO:{yolo_ratio*100:.0f}%, GT:{(1-yolo_ratio)*100:.0f}%)")
    
    # =============================
    # Step 1: Extract YOLO Crops
    # =============================
    yolo_crops = []
    yolo_labels = []
    
    if logger:
        logger.info(f"🔍 Extracting YOLO crops (conf > {yolo_conf_thresh})...")
    
    for img_path in tqdm(image_paths, desc="YOLO crops", ncols=90):
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        h, w = img_bgr.shape[:2]
        
        # Load GT for verification
        label_path = str(img_path).replace("/images/", "/labels/").replace(".jpg", ".txt")
        if not os.path.exists(label_path):
            continue
        
        gt_boxes = []
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:5])
                gt_boxes.append((cls, xc, yc, bw, bh))
        
        if len(gt_boxes) == 0:
            continue
        
        # Run YOLO detection
        yolo_dets = detector.predict([img_bgr], conf=yolo_conf_thresh, iou=0.5, imgsz=800)[0]
        
        if yolo_dets is None or len(yolo_dets) == 0:
            continue
        
        # Match YOLO to GT and extract verified crops
        #matched_pairs = match_detections_to_gt_improved(yolo_dets, gt_boxes, w, h, iou_thresh=0.3)
        matched_pairs = match_detections_to_gt(yolo_dets, gt_boxes, w, h, iou_thresh=0.5)
        
        for gt_cls, yolo_idx, iou in matched_pairs:
            x1, y1, x2, y2, conf, yolo_cls = yolo_dets[yolo_idx]
            
            # Only keep if classes match
            if int(yolo_cls) != gt_cls:
                continue
            
            # Extract with realistic padding (simulate detection variance)
            x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
            pad_ratio = random.uniform(0.03, 0.12)  # Variable padding
            pad_w = int((x2 - x1) * pad_ratio)
            pad_h = int((y2 - y1) * pad_ratio)
            
            # Add small jitter (±3%)
            jitter_x = random.randint(-int((x2-x1)*0.03), int((x2-x1)*0.03))
            jitter_y = random.randint(-int((y2-y1)*0.03), int((y2-y1)*0.03))
            
            x1 = max(0, x1 - pad_w + jitter_x)
            y1 = max(0, y1 - pad_h + jitter_y)
            x2 = min(w, x2 + pad_w + jitter_x)
            y2 = min(h, y2 + pad_h + jitter_y)
            
            crop = img_bgr[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            
            # Process
            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            crop_tensor = base_transform(crop_rgb)
            crop_tensor = aug_transform(crop_tensor)
            
            yolo_crops.append(crop_tensor)
            yolo_labels.append(gt_cls)
    
    if logger:
        logger.info(f"✅ Extracted {len(yolo_crops)} YOLO crops")
    
    # =============================
    # Step 2: Extract GT Crops
    # =============================
    gt_crops = []
    gt_labels = []
    
    if logger:
        logger.info("📋 Extracting GT crops...")
    
    for img_path in tqdm(image_paths, desc="GT crops", ncols=90):
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        h, w = img_bgr.shape[:2]
        
        # Load GT labels
        label_path = str(img_path).replace("/images/", "/labels/").replace(".jpg", ".txt")
        if not os.path.exists(label_path):
            continue
        
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                
                cls = int(parts[0])
                xc, yc, box_w, box_h = map(float, parts[1:5])
                
                # Convert to pixels
                x1 = int((xc - box_w/2) * w)
                y1 = int((yc - box_h/2) * h)
                x2 = int((xc + box_w/2) * w)
                y2 = int((yc + box_h/2) * h)
                
                # Standard padding (consistent)
                pad_ratio = 0.08  # Fixed 8% padding for GT
                pad_w = int((x2 - x1) * pad_ratio)
                pad_h = int((y2 - y1) * pad_ratio)
                x1 = max(0, x1 - pad_w)
                y1 = max(0, y1 - pad_h)
                x2 = min(w, x2 + pad_w)
                y2 = min(h, y2 + pad_h)
                
                # Extract crop
                crop = img_bgr[y1:y2, x1:x2]
                if crop.size == 0:
                    continue
                
                # Process
                crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                crop_tensor = base_transform(crop_rgb)
                crop_tensor = aug_transform(crop_tensor)
                
                gt_crops.append(crop_tensor)
                gt_labels.append(cls)
    
    if logger:
        logger.info(f"✅ Extracted {len(gt_crops)} GT crops")
    
    # =============================
    # Step 3: Mix Crops According to Ratio
    # =============================
    if len(yolo_crops) == 0 or len(gt_crops) == 0:
        if logger:
            logger.error("❌ Failed to extract both YOLO and GT crops!")
        return None, None
    
    # Calculate target counts
    total_yolo = len(yolo_crops)
    total_gt = len(gt_crops)
    
    # Adjust to achieve desired ratio
    if total_yolo / (total_yolo + total_gt) < yolo_ratio:
        # Not enough YOLO crops, use all and adjust GT
        n_yolo = total_yolo
        n_gt = int(total_yolo * (1 - yolo_ratio) / yolo_ratio)
    else:
        # Enough YOLO crops, subsample to ratio
        n_gt = total_gt
        n_yolo = int(total_gt * yolo_ratio / (1 - yolo_ratio))
    
    # Ensure we don't exceed available crops
    n_yolo = min(n_yolo, total_yolo)
    n_gt = min(n_gt, total_gt)
    
    # Random sampling
    yolo_indices = random.sample(range(total_yolo), n_yolo)
    gt_indices = random.sample(range(total_gt), n_gt)
    
    # Combine
    mixed_crops = [yolo_crops[i] for i in yolo_indices] + [gt_crops[i] for i in gt_indices]
    mixed_labels = [yolo_labels[i] for i in yolo_indices] + [gt_labels[i] for i in gt_indices]
    
    # Shuffle
    combined = list(zip(mixed_crops, mixed_labels))
    random.shuffle(combined)
    mixed_crops, mixed_labels = zip(*combined)
    
    actual_yolo_ratio = n_yolo / (n_yolo + n_gt)
    
    if logger:
        logger.info(f"🎯 Mixed dataset created:")
        logger.info(f"   - YOLO crops: {n_yolo} ({actual_yolo_ratio*100:.1f}%)")
        logger.info(f"   - GT crops: {n_gt} ({(1-actual_yolo_ratio)*100:.1f}%)")
        logger.info(f"   - Total: {len(mixed_crops)} crops")
    
    return torch.stack(mixed_crops), list(mixed_labels)

def extract_crops_from_gt_labels(image_paths, crop_size=320, normalize=True, augment=False):
    """
    Generate crops directly from GT annotations (.txt files).
    This ensures training crops match the ground truth boxes exactly.
    """
    import torchvision.transforms as T
    
    crops, labels = [], []
    
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    
    # Base transform
    base_transform = T.Compose([
        T.ToTensor(),
        T.Resize((crop_size, crop_size), antialias=True),
    ])
    
    # Augmentation (same as in extract_crops_from_detections)
    if augment:
        aug_transform = T.Compose([
            T.RandomApply([T.GaussianBlur(3, sigma=(0.1, 1.0))], p=0.3),
            T.RandomApply([T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.05)], p=0.4),
            T.RandomAdjustSharpness(sharpness_factor=1.5, p=0.2),
            T.Normalize(mean=mean, std=std) if normalize else T.Lambda(lambda x: x),
        ])
    else:
        aug_transform = T.Compose([
            T.Normalize(mean=mean, std=std) if normalize else T.Lambda(lambda x: x),
        ])
    
    for img_path in tqdm(image_paths, desc="Extracting GT crops", ncols=90):
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        h, w = img_bgr.shape[:2]
        
        # Load GT labels
        label_path = str(img_path).replace("/images/", "/labels/").replace(".jpg", ".txt")
        if not os.path.exists(label_path):
            continue
        
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                
                cls = int(parts[0])
                xc, yc, box_w, box_h = map(float, parts[1:5])
                
                # Convert normalized coords to pixels
                x1 = int((xc - box_w/2) * w)
                y1 = int((yc - box_h/2) * h)
                x2 = int((xc + box_w/2) * w)
                y2 = int((yc + box_h/2) * h)
                
                # Add padding (with variance if augment=True)
                if augment:
                    pad_ratio = random.uniform(0.0, 0.10)
                else:
                    pad_ratio = 0.05
                
                pad_w = int((x2 - x1) * pad_ratio)
                pad_h = int((y2 - y1) * pad_ratio)
                x1 = max(0, x1 - pad_w)
                y1 = max(0, y1 - pad_h)
                x2 = min(w, x2 + pad_w)
                y2 = min(h, y2 + pad_h)
                
                # Extract crop
                crop = img_bgr[y1:y2, x1:x2]
                if crop.size == 0:
                    continue
                
                # Process
                crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                crop_tensor = base_transform(crop_rgb)
                crop_tensor = aug_transform(crop_tensor)
                
                crops.append(crop_tensor)
                labels.append(cls)
    
    if not crops:
        return None, None
    
    return torch.stack(crops), labels

def extract_verified_yolo_crops(detector, image_paths, crop_size=224, conf_thresh=0.6, iou_thresh=0.5, normalize=True, augment=True, logger=None):
    """
    Generate crops from YOLO detections with verification against GT labels.
    Only keeps crops where YOLO class matches GT class AND IoU > threshold.
    
    Args:
        detector: DetectorWrapper instance
        image_paths: list of image paths
        crop_size: output crop size
        conf_thresh: YOLO confidence threshold (higher = more reliable)
        iou_thresh: IoU threshold for matching
        normalize: apply ImageNet normalization
        augment: apply augmentation
    
    Returns:
        verified_crops, verified_labels
    """
    import torchvision.transforms as T
    
    verified_crops = []
    verified_labels = []
    
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    
    base_transform = T.Compose([
        T.ToTensor(),
        T.Resize((crop_size, crop_size), antialias=True),
    ])
    
    if augment:
        aug_transform = T.Compose([
            T.RandomApply([T.GaussianBlur(3, sigma=(0.1, 1.0))], p=0.3),
            T.RandomApply([T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.05)], p=0.4),
            T.RandomAdjustSharpness(sharpness_factor=1.5, p=0.2),
            T.Normalize(mean=mean, std=std) if normalize else T.Lambda(lambda x: x),
        ])
    else:
        aug_transform = T.Compose([
            T.Normalize(mean=mean, std=std) if normalize else T.Lambda(lambda x: x),
        ])
    
    if logger:
        logger.info(f"🔍 Extracting verified YOLO crops (conf>{conf_thresh}, IoU>{iou_thresh})...")
    
    for img_path in tqdm(image_paths, desc="Extracting verified YOLO crops", ncols=90):
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        h, w = img_bgr.shape[:2]
        
        # Load GT boxes
        label_path = str(img_path).replace("/images/", "/labels/").replace(".jpg", ".txt")
        if not os.path.exists(label_path):
            continue
        
        gt_boxes = []
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls = int(parts[0])
                xc, yc, box_w, box_h = map(float, parts[1:5])
                gt_boxes.append((cls, xc, yc, box_w, box_h))
        
        if len(gt_boxes) == 0:
            continue
        
        # Run YOLO detection with HIGH confidence
        yolo_dets = detector.predict([img_bgr], conf=conf_thresh, iou=0.45)[0]
        
        if yolo_dets is None or len(yolo_dets) == 0:
            continue
        
        # Match YOLO detections to GT
        matched_pairs = match_detections_to_gt(yolo_dets, gt_boxes, w, h, iou_thresh=iou_thresh)
        
        # Extract verified crops
        for gt_cls, yolo_idx, iou in matched_pairs:
            x1, y1, x2, y2, conf, yolo_cls = yolo_dets[yolo_idx]
            
            # Only keep if classes match
            if int(yolo_cls) != gt_cls:
                continue
            
            # Extract crop
            x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
            
            # Add padding (same as YOLO inference)
            pad_ratio = 0.05
            pad_w = int((x2 - x1) * pad_ratio)
            pad_h = int((y2 - y1) * pad_ratio)
            x1 = max(0, x1 - pad_w)
            y1 = max(0, y1 - pad_h)
            x2 = min(w, x2 + pad_w)
            y2 = min(h, y2 + pad_h)
            
            crop = img_bgr[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            
            # Process
            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            crop_tensor = base_transform(crop_rgb)
            crop_tensor = aug_transform(crop_tensor)
            
            verified_crops.append(crop_tensor)
            verified_labels.append(gt_cls)
    
    if logger:
        logger.info(f"✅ Extracted {len(verified_crops)} verified YOLO crops")
    
    if not verified_crops:
        return None, None
    
    return torch.stack(verified_crops), verified_labels

def match_detections_to_gt(yolo_dets, gt_boxes, img_w, img_h, iou_thresh=0.5):
    """
    Match YOLO detections to GT boxes using IoU.
    Returns list of (gt_class, yolo_crop_index) tuples.
    """
    matched_pairs = []
    
    for crop_idx, yolo_det in enumerate(yolo_dets):
        x1, y1, x2, y2, conf, yolo_cls = yolo_det
        yolo_box = [x1, y1, x2, y2]
        
        best_iou = 0
        best_gt_cls = None
        
        for gt_cls, xc, yc, w, h in gt_boxes:
            # Convert GT normalized coords to pixels
            gt_x1 = (xc - w/2) * img_w
            gt_y1 = (yc - h/2) * img_h
            gt_x2 = (xc + w/2) * img_w
            gt_y2 = (yc + h/2) * img_h
            gt_box = [gt_x1, gt_y1, gt_x2, gt_y2]
            
            # Calculate IoU
            iou = calculate_iou(yolo_box, gt_box)
            
            if iou > best_iou:
                best_iou = iou
                best_gt_cls = gt_cls
        
        # Only consider matches above threshold
        if best_iou >= iou_thresh:
            matched_pairs.append((best_gt_cls, crop_idx, best_iou))
    
    return matched_pairs

#def match_detections_to_gt(yolo_dets, gt_boxes, img_w, img_h, iou_thresh=0.5):
    """
    Match YOLO detections (2 classes) to GT (6 classifier classes).

    YOLO classes:
        0 = component
        1 = solder

    CLASSIFIER_CLASS_NAMES:
        0 = bad_alignment
        1 = exc_solder
        2 = good_alignment
        3 = good_solder
        4 = poor_solder
        5 = spike

    Allowed mapping:
        YOLO 0 -> GT {0, 2}
        YOLO 1 -> GT {1, 3, 4, 5}
    """

    COMPONENT_GT = {0, 2}                # bad_alignment, good_alignment
    SOLDER_GT = {1, 3, 4, 5}             # exc_solder, good_solder, poor_solder, spike

    matched_pairs = []

    for det_idx, det in enumerate(yolo_dets):
        x1, y1, x2, y2, conf, yolo_cls = det
        yolo_box = [x1, y1, x2, y2]

        best_iou = 0
        best_gt = None

        # ---- find best-IoU GT for this detection ----
        for gt_cls, xc, yc, bw, bh in gt_boxes:
            gt_x1 = (xc - bw/2) * img_w
            gt_y1 = (yc - bh/2) * img_h
            gt_x2 = (xc + bw/2) * img_w
            gt_y2 = (yc + bh/2) * img_h
            gt_box = [gt_x1, gt_y1, gt_x2, gt_y2]

            iou = calculate_iou(yolo_box, gt_box)
            if iou > best_iou:
                best_iou = iou
                best_gt = gt_cls

        if best_iou < iou_thresh:
            continue

        # ---- enforce category consistency ----
        if int(yolo_cls) == 0:  # component
            if best_gt not in COMPONENT_GT:
                continue
        else:  # solder
            if best_gt not in SOLDER_GT:
                continue

        matched_pairs.append((best_gt, det_idx, best_iou))

    return matched_pairs

# Attempt to import ultralytics and timm
try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
except Exception:
    ULTRALYTICS_AVAILABLE = False

try:
    import timm
    TIMM_AVAILABLE = True
except Exception:
    TIMM_AVAILABLE = False

# torchvision fallback
import torchvision.transforms.functional as TF
from PIL import Image
import torchvision.transforms as transforms



class DetectorWrapper:
    """
    Unified wrapper for YOLOv8:
      - train(...)
      - predict(..., **kwargs)
      - extract_crops_from_detections(..., out_dir=None)
      - extract_crops(image_paths, out_dir, ...)
      - evaluate_performance(...)
    """
    def __init__(self, model_path: Optional[str] = None, device: str = 'cpu'):
        self.device = device
        self.model = None
        if model_path:
            self.load(model_path, device=device)

    # =============================
    #        MODEL LOADING
    # =============================
    def load(self, model_path: str, device: str = 'cpu'):
        self.model = YOLO(model_path)
        self.model.to(device)
        self.model.eval()
        coco_classes = ['person', 'bicycle', 'car', 'dog', 'chair']
        if any(c in self.model.names.values() for c in coco_classes):
            print("⚠️ Loaded COCO-pretrained model. Please fine-tune on PCB dataset.")
        else:
            print("✅ Loaded custom-trained model for solder inspection.")

    # =============================
    #        TRAINING
    # =============================
    def train(self, data_yaml: str, epochs: int = 100, imgsz: int = 640, batch: int = 8,
              project: str = "runs/detect", name: str = "yolo_train", lr0: float = 0.003,
              patience: int = 20, yolo_pretrained_version: str = "yolov8n.pt", lrf: float = 0.05, class_weights: Optional[List[float]] = None, **kwargs):
        if self.model is None:
            self.model = YOLO(yolo_pretrained_version)
        # Calculate class weights if not provided
        if class_weights is None:
            class_weights = self._calculate_class_weights(data_yaml)
            print(f"📊 Calculated class weights: {class_weights}")
        print(f"🚀 Starting training for {epochs} epochs on {data_yaml}")

        results = self.model.train(
            data=data_yaml, 
            epochs=epochs, 
            imgsz=imgsz, 
            batch=batch,
            project=project, 
            name=name, 
            lr0=lr0, 
            patience=patience, 
            device=self.device,
            lrf=lrf,
            
            # Optimizer
            optimizer="SGD",
            momentum=0.937,
            weight_decay=0.0005,
            
            # Enable multi-scale
            multi_scale=False,
            
            # Augmentation (optimized)
            mosaic=0.5,        
            mixup=0.15,        
            copy_paste=0.3,    
            flipud=0.0,        
            fliplr=0.5,
            
            # Color/geometric augmentation
            hsv_h=0.015, 
            hsv_s=0.7, 
            hsv_v=0.4,
            degrees=5.0, 
            translate=0.1,
            scale=0.5, 
            shear=0.1,
            
            # Training parameters
            iou=0.7,
            close_mosaic=10,
            amp=True,
        )
        print("✅ Training completed.")
        return results
    
    def _calculate_class_weights(self, data_yaml: str):
        """Calculate inverse frequency weights for classes"""
        import yaml
        from pathlib import Path
        from collections import Counter
        
        # Load data.yaml
        with open(data_yaml, 'r') as f:
            data = yaml.safe_load(f)
        
        # Count classes in training set
        train_labels_dir = Path(data['path']) / 'train' / 'labels'
        class_counts = Counter()
        
        for label_file in train_labels_dir.glob("*.txt"):
            with open(label_file, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cls = int(parts[0])
                        class_counts[cls] += 1
        
        # Calculate inverse frequency weights
        total = sum(class_counts.values())
        num_classes = len(class_counts)
        
        weights = []
        for cls_id in range(num_classes):
            count = class_counts.get(cls_id, 1)
            weight = total / (num_classes * count)
            weights.append(weight)
        
        # Normalize to sum=num_classes
        weights = [w / (sum(weights) / num_classes) for w in weights]
        
        return weights

    def fine_tune_train(self, data_yaml: str, epochs: int = 100, imgsz: int = 640, batch: int = 8,
                project: str = "runs/detect", name: str = "yolo_train", lr0: float = 0.003,
                patience: int = 30, yolo_best_path: str = "yolov8s.pt", lrf: float = 0.05):

        self.model = YOLO(yolo_best_path)
        print(f"🚀 Starting fine-tune training for {epochs} epochs on {data_yaml}")
        results_finetune = self.model.train(
            data=data_yaml,
            epochs=epochs,                # short refinement stage
            imgsz=imgsz,                # keep resolution
            batch=batch,
            lr0=lr0,               # smaller LR for stability
            lrf=lrf,                # slower decay
            optimizer="AdamW",        # better for classifier refinement
            momentum=0.937,
            weight_decay=0.0001,      # lighter regularization now
            cos_lr=True,
            patience=15,              # early stop if stable

            # mild but diverse augmentation
            hsv_h=0.02, hsv_s=0.7, hsv_v=0.5,
            degrees=5.0, translate=0.1, scale=0.5, shear=0.1,
            mosaic=0.3, mixup=0.05,
            # flipud=0.5, fliplr=0.5,

            label_smoothing=0.1,      # smoother class boundaries
            freeze=10,                # freeze backbone for 10 epochs
            project=project,
            name=name,
            
        )
        print("✅ Fine-Tune Training completed.")
        return results_finetune

    def predict(
        self,
        imgs: List[Union[str, np.ndarray]],
        conf: float = 0.25,
        iou: float = 0.45,
        visualize: bool = False,
        save_dir: Optional[str] = None,
        imgsz: int = 800
    ):
        """Low-memory safe inference for YOLOv8. Supports both file paths and numpy images."""
        if self.model is None:
            raise RuntimeError("Model not loaded. Call .load() first.")

        out = []
        print("[INFO] YOLO inference (safe mode, FP32, per image)...")
        Path(save_dir).mkdir(parents=True, exist_ok=True) if save_dir else None

        for i, img_in in enumerate(tqdm(imgs, desc="Predicting", ncols=90)):
            try:
                torch.cuda.empty_cache()

                # ✅ Detect input type
                if isinstance(img_in, np.ndarray):
                    source = img_in  # in-memory RGB image
                elif isinstance(img_in, (str, Path)):
                    source = str(img_in)  # file path
                else:
                    print(f"⚠️ Unsupported input type: {type(img_in)} — skipping")
                    continue

                with torch.no_grad():
                    results = self.model.predict(
                        source=source,
                        device=self.device,
                        conf=conf,
                        iou=iou,
                        imgsz=800,
                        stream=False,
                        verbose=False,
                        half=False
                    )

                r = results[0]
                dets = []
                im0 = r.orig_img
                boxes = r.boxes

                if boxes is not None and len(boxes) > 0:
                    for b in boxes:
                        x1, y1, x2, y2 = b.xyxy.cpu().numpy().flatten().tolist()
                        confv = float(b.conf.cpu().item())
                        cls = int(b.cls.cpu().item())
                        dets.append([x1, y1, x2, y2, confv, cls])

                        if visualize:
                            label = f"{self.model.names[cls]} {confv:.2f}"
                            cv2.rectangle(im0, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                            cv2.putText(im0, label, (int(x1), int(y1) - 10),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

                    if visualize and save_dir:
                        save_path = Path(save_dir) / f"vis_{i}.jpg"
                        cv2.imwrite(str(save_path), im0)

                out.append(dets)
                del results
                torch.cuda.empty_cache()

            except torch.cuda.OutOfMemoryError:
                print(f"⚠️ Skipping image {i}: CUDA OOM")
                torch.cuda.empty_cache()
                continue
            except Exception as e:
                print(f"❌ Error on image {i}: {e}")
                torch.cuda.empty_cache()
                continue

        return out
    
    def extract_crops_from_detections(
        self,
        imgs_bgr,
        detections,
        crop_size=320,
        normalize=True,
        out_dir=None,
        augment=False  # NEW: enable augmentation for training
    ):
        """
        Extract crops with OPTIONAL augmentation to fix training-inference gap.
        
        Args:
            augment: If True (during training), applies:
                - Variable padding (0-10% instead of fixed 5%)
                - Small bbox jitter (±5% shift)
                - Scale variance (±8%)
                - Color jitter & blur
                
            Set augment=True when generating training crops
            Set augment=False during inference
        """
        import torchvision.transforms as T

        crops, crop_classes = [], []

        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]

        # Base transform (always applied)
        base_transform = T.Compose([
            T.ToTensor(),
            T.Resize((crop_size, crop_size), antialias=True),
        ])

        # Augmentation transform (only if augment=True)
        if augment:
            aug_transform = T.Compose([
                T.RandomApply([T.GaussianBlur(3, sigma=(0.1, 1.0))], p=0.3),
                T.RandomApply([T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.05)], p=0.4),
                T.RandomAdjustSharpness(sharpness_factor=1.5, p=0.2),
                T.Normalize(mean=mean, std=std) if normalize else T.Lambda(lambda x: x),
            ])
        else:
            aug_transform = T.Compose([
                T.Normalize(mean=mean, std=std) if normalize else T.Lambda(lambda x: x),
            ])

        for img_bgr, det in zip(imgs_bgr, detections):
            if det is None or len(det) == 0:
                continue
            h, w = img_bgr.shape[:2]
            
            for *xyxy, conf, cls in det:
                x1, y1, x2, y2 = map(int, xyxy)

                # ✅ FIX: Realistic bbox variance (only when augment=True)
                if augment:
                    # Variable padding (0-10% random)
                    pad_ratio = random.uniform(0.0, 0.10)
                    
                    # Small bbox jitter (±5%)
                    bbox_w, bbox_h = x2 - x1, y2 - y1
                    shift_x = random.randint(-int(bbox_w * 0.05), int(bbox_w * 0.05))
                    shift_y = random.randint(-int(bbox_h * 0.05), int(bbox_h * 0.05))
                    x1, x2 = x1 + shift_x, x2 + shift_x
                    y1, y2 = y1 + shift_y, y2 + shift_y
                    
                    # Scale variance (±8%)
                    scale = random.uniform(0.92, 1.08)
                    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                    x1 = int(cx - (cx - x1) * scale)
                    x2 = int(cx + (x2 - cx) * scale)
                    y1 = int(cy - (cy - y1) * scale)
                    y2 = int(cy + (y2 - cy) * scale)
                else:
                    # Fixed 5% padding during inference (original behavior)
                    pad_ratio = 0.05

                # Apply padding
                pad_w = int((x2 - x1) * pad_ratio)
                pad_h = int((y2 - y1) * pad_ratio)
                x1 = max(0, x1 - pad_w)
                y1 = max(0, y1 - pad_h)
                x2 = min(w, x2 + pad_w)
                y2 = min(h, y2 + pad_h)

                crop = img_bgr[y1:y2, x1:x2]
                if crop.size == 0:
                    continue

                # Convert BGR→RGB
                crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                
                # Apply transforms
                crop_tensor = base_transform(crop_rgb)
                crop_tensor = aug_transform(crop_tensor)
                
                crops.append(crop_tensor)
                crop_classes.append(int(cls))

                # Optional: save crops to disk
                if out_dir:
                    os.makedirs(out_dir, exist_ok=True)
                    fname = f"{len(crops):06d}_cls{int(cls)}.jpg"
                    cv2.imwrite(os.path.join(out_dir, fname), crop)

        if not crops:
            return None, None

        crops_tensor = torch.stack(crops)
        return crops_tensor, crop_classes

    def evaluate_performance(
        self,
        data_yaml: str,
        imgsz: int = 640,
        conf: float = 0.35,
        iou: float = 0.5,
        batch: int = 8,
        half: bool = False,
        save_dir: Optional[str] = None,
        show_per_class: bool = True
    ):
        """
        Run YOLO validation and summarize key performance metrics.
        
        Args:
            data_yaml: Path to data.yaml
            imgsz: Image size for validation
            conf: Confidence threshold
            iou: IoU threshold for NMS
            batch: Batch size
            half: Use FP16
            save_dir: Directory to save detailed results
            show_per_class: Print per-class metrics
        
        Returns:
            dict: Summary metrics + per-class breakdown
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Cannot evaluate.")

        print("📊 Running validation...")
        t_start = time.time()
        
        # Run YOLO validation
        metrics = self.model.val(
            data=data_yaml,
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            batch=batch,
            half=half,
            plots=False,
            save=False,
            verbose=False
        )
        
        t_total = time.time() - t_start

        # ========================================
        # Extract Overall Metrics
        # ========================================
        map50_95 = float(metrics.box.map)       # mAP@[0.5:0.95]
        map50    = float(metrics.box.map50)     # mAP@0.5
        map75    = float(metrics.box.map75)     # mAP@0.75
        
        # Mean metrics across classes
        recall_mean = float(metrics.box.r.mean())
        precision_mean = float(metrics.box.p.mean())
        
        # Speed metrics
        preprocess_ms = metrics.speed.get('preprocess', 0)
        inference_ms = metrics.speed.get('inference', 0)
        postprocess_ms = metrics.speed.get('loss', 0)  # Called 'loss' in Ultralytics
        
        # Calculate FPS (images per second)
        total_ms_per_image = preprocess_ms + inference_ms + postprocess_ms
        fps = 1000.0 / total_ms_per_image if total_ms_per_image > 0 else 0.0

        # ========================================
        # Extract Per-Class Metrics
        # ========================================
        per_class_metrics = {}
        
        if hasattr(metrics.box, 'ap_class_index'):
            # Get class names
            class_names = self.model.names  # Dict: {0: 'class_name', ...}
            
            # Per-class AP, precision, recall
            for i, cls_idx in enumerate(metrics.box.ap_class_index):
                cls_name = class_names.get(int(cls_idx), f"class_{cls_idx}")
                
                per_class_metrics[cls_name] = {
                    "class_id": int(cls_idx),
                    "ap50": float(metrics.box.ap50[i]) if i < len(metrics.box.ap50) else 0.0,
                    "ap": float(metrics.box.ap[i]) if i < len(metrics.box.ap) else 0.0,
                    "precision": float(metrics.box.p[i]) if i < len(metrics.box.p) else 0.0,
                    "recall": float(metrics.box.r[i]) if i < len(metrics.box.r) else 0.0,
                }

        # ========================================
        # Print Summary
        # ========================================
        print("\n" + "="*60)
        print("📈 YOLO Performance Summary")
        print("="*60)
        print(f"⏱️  Total validation time: {t_total:.2f}s")
        print(f"⚡ Inference FPS: {fps:.2f} images/sec")
        print(f"⏳ Latency breakdown:")
        print(f"   - Preprocess:  {preprocess_ms:.2f} ms")
        print(f"   - Inference:   {inference_ms:.2f} ms")
        print(f"   - Postprocess: {postprocess_ms:.2f} ms")
        print(f"   - Total:       {total_ms_per_image:.2f} ms/image")
        print(f"\n📊 Detection Metrics:")
        print(f"   - mAP@50:      {map50:.4f}")
        print(f"   - mAP@75:      {map75:.4f}")
        print(f"   - mAP@50-95:   {map50_95:.4f}")
        print(f"   - Precision:   {precision_mean:.4f}")
        print(f"   - Recall:      {recall_mean:.4f}")
        
        # ========================================
        # Print Per-Class Metrics
        # ========================================
        if show_per_class and per_class_metrics:
            print(f"\n📋 Per-Class Metrics:")
            print(f"{'Class':<20} {'AP@50':>8} {'AP@50-95':>8} {'Precision':>10} {'Recall':>8}")
            print("-" * 60)
            
            for cls_name, metrics_dict in sorted(per_class_metrics.items()):
                print(f"{cls_name:<20} "
                    f"{metrics_dict['ap50']:>8.3f} "
                    f"{metrics_dict['ap']:>8.3f} "
                    f"{metrics_dict['precision']:>10.3f} "
                    f"{metrics_dict['recall']:>8.3f}")
            
            # Highlight best and worst classes
            sorted_by_ap = sorted(per_class_metrics.items(), 
                                key=lambda x: x[1]['ap50'], 
                                reverse=True)
            best_class = sorted_by_ap[0]
            worst_class = sorted_by_ap[-1]
            
            print(f"\n🏆 Best:  {best_class[0]} (AP50={best_class[1]['ap50']:.3f})")
            print(f"⚠️  Worst: {worst_class[0]} (AP50={worst_class[1]['ap50']:.3f})")
        
        print("="*60 + "\n")

        # ========================================
        # Save Detailed Results
        # ========================================
        summary = {
            "validation_time_sec": t_total,
            "fps": fps,
            "latency": {
                "preprocess_ms": preprocess_ms,
                "inference_ms": inference_ms,
                "postprocess_ms": postprocess_ms,
                "total_ms": total_ms_per_image
            },
            "overall": {
                "mAP50": map50,
                "mAP75": map75,
                "mAP50_95": map50_95,
                "precision": precision_mean,
                "recall": recall_mean
            },
            "per_class": per_class_metrics
        }
        
        if save_dir:
            import json
            from pathlib import Path
            
            save_path = Path(save_dir)
            save_path.mkdir(parents=True, exist_ok=True)
            
            # Save JSON
            json_file = save_path / "yolo_eval_metrics.json"
            with open(json_file, 'w') as f:
                json.dump(summary, f, indent=2)
            
            print(f"💾 Saved detailed metrics to: {json_file}")
            
            # Save confusion matrix (if available)
            if hasattr(metrics, 'confusion_matrix') and metrics.confusion_matrix is not None:
                try:
                    import matplotlib.pyplot as plt
                    import seaborn as sns
                    
                    conf_matrix = metrics.confusion_matrix.matrix
                    class_names = [self.model.names[i] for i in range(len(self.model.names))]
                    
                    plt.figure(figsize=(10, 8))
                    sns.heatmap(
                        conf_matrix, 
                        annot=True, 
                        fmt='.0f',
                        cmap='Blues',
                        xticklabels=class_names + ['background'],
                        yticklabels=class_names + ['background']
                    )
                    plt.title('YOLO Confusion Matrix')
                    plt.ylabel('True Label')
                    plt.xlabel('Predicted Label')
                    plt.tight_layout()
                    
                    conf_matrix_file = save_path / "yolo_confusion_matrix.png"
                    plt.savefig(conf_matrix_file, dpi=150)
                    plt.close()
                    
                    print(f"📊 Saved confusion matrix to: {conf_matrix_file}")
                except Exception as e:
                    print(f"⚠️ Could not save confusion matrix: {e}")
        
        return summary
    
def evaluate_detection_coverage(detector, image_paths, conf=0.35, iou=0.45, save_dir=None, logger=None):
    if logger:
        logger.info("🔍 Analyzing YOLO Detection Coverage...")

    # Track statistics
    total_gt_objects = 0
    detected_objects = 0

    # Per-class statistics
    class_stats = {i: {'total': 0, 'detected': 0, 'missed': 0} for i in range(6)}

    # Per-image statistics
    coverage_per_image = []
    images_with_missed = []

    for img_path in tqdm(image_paths, desc="Analyzing coverage", ncols=90):
        # Load GT labels
        label_path = str(img_path).replace("/images/", "/labels/").replace(".jpg", ".txt")
        
        if not os.path.exists(label_path):
            continue
        
        # Parse GT boxes
        gt_boxes = []
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        
        h, w = img_bgr.shape[:2]
        
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                
                cls = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:5])
                
                # Convert to pixel coordinates
                x1 = (xc - bw/2) * w
                y1 = (yc - bh/2) * h
                x2 = (xc + bw/2) * w
                y2 = (yc + bh/2) * h
                
                gt_boxes.append((cls, x1, y1, x2, y2))
                class_stats[cls]['total'] += 1
                total_gt_objects += 1
        
        if len(gt_boxes) == 0:
            continue
        
        # Run YOLO detection
        detections = detector.predict([img_bgr], conf=conf, iou=iou)[0]
        
        # Match detections to GT
        matched_gt = set()
        
        if detections is not None and len(detections) > 0:
            for gt_idx, (gt_cls, gt_x1, gt_y1, gt_x2, gt_y2) in enumerate(gt_boxes):
                gt_box = [gt_x1, gt_y1, gt_x2, gt_y2]
                
                best_iou = 0
                best_match = None
                
                for det_idx, det in enumerate(detections):
                    det_x1, det_y1, det_x2, det_y2, det_conf, det_cls = det
                    det_box = [det_x1, det_y1, det_x2, det_y2]
                    
                    iou_score = calculate_iou(gt_box, det_box)
                    
                    # Match if IoU > threshold AND class matches
                    if iou_score > 0.5 and int(det_cls) == gt_cls:
                        if iou_score > best_iou:
                            best_iou = iou_score
                            best_match = det_idx
                
                if best_match is not None:
                    matched_gt.add(gt_idx)
                    class_stats[gt_cls]['detected'] += 1
                    detected_objects += 1
                else:
                    class_stats[gt_cls]['missed'] += 1
        else:
            # No detections at all
            for gt_cls, _, _, _, _ in gt_boxes:
                class_stats[gt_cls]['missed'] += 1
        
        # Calculate coverage for this image
        num_detected = len(matched_gt)
        num_gt = len(gt_boxes)
        coverage = num_detected / num_gt if num_gt > 0 else 0
        
        coverage_per_image.append({
            'image': Path(img_path).name,
            'total_gt': num_gt,
            'detected': num_detected,
            'missed': num_gt - num_detected,
            'coverage': coverage
        })
        
        # Track images with missed detections
        if num_detected < num_gt:
            images_with_missed.append({
                'image': str(img_path),
                'missed': num_gt - num_detected,
                'coverage': coverage
            })

    # Calculate overall metrics
    overall_recall = detected_objects / total_gt_objects if total_gt_objects > 0 else 0

    # Calculate per-class recall
    per_class_recall = {}
    for cls_id in range(6):
        total = class_stats[cls_id]['total']
        detected = class_stats[cls_id]['detected']
        recall = detected / total if total > 0 else 0
        per_class_recall[cls_id] = recall

    # Print results
    if logger:
        logger.info("\n" + "="*60)
        logger.info("📊 YOLO DETECTION COVERAGE ANALYSIS")
        logger.info("="*60)
        logger.info(f"⚠️  CRITICAL METRIC: Detection Recall = {overall_recall*100:.2f}%")
        logger.info(f"   → YOLO missed {(1-overall_recall)*100:.1f}% of all defects!")
        logger.info(f"   → Total GT objects: {total_gt_objects}")
        logger.info(f"   → Detected: {detected_objects}")
        logger.info(f"   → Missed: {total_gt_objects - detected_objects}")
        logger.info("\n📋 Per-Class Detection Recall:")
        
        for cls_id in range(6):
            stats = class_stats[cls_id]
            if stats['total'] > 0:
                recall = per_class_recall[cls_id]
                logger.info(f"   Class {cls_id} ({YOLO_CLASS_NAMES.get(cls_id, 'Unknown')}): "
                        f"{recall*100:.1f}% ({stats['detected']}/{stats['total']} detected, "
                        f"{stats['missed']} missed)")
        
        logger.info(f"\n🚨 Images with Missed Detections: {len(images_with_missed)}/{len(coverage_per_image)}")
        
        # Show worst cases
        worst_images = sorted(images_with_missed, key=lambda x: x['missed'], reverse=True)[:5]
        if worst_images:
            logger.info("\n⚠️  Top 5 Worst Images (Most Missed Detections):")
            for img_info in worst_images:
                logger.info(f"   {Path(img_info['image']).name}: "
                        f"Missed {img_info['missed']} objects "
                        f"(coverage: {img_info['coverage']*100:.1f}%)")
        
        logger.info("="*60 + "\n")

    # Save results
    results = {
        'overall_recall': overall_recall,
        'total_gt': total_gt_objects,
        'detected': detected_objects,
        'missed': total_gt_objects - detected_objects,
        'per_class_recall': per_class_recall,
        'class_stats': class_stats,
        'coverage_per_image': coverage_per_image,
        'images_with_missed': images_with_missed
    }

    if save_dir:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Save JSON
        import json
        with open(save_dir / 'detection_coverage.json', 'w') as f:
            json.dump(results, f, indent=2)
        
        # Generate visualizations
        _visualize_detection_coverage(results, save_dir, logger)

    return results

def _visualize_detection_coverage(results, save_dir, logger):
    if logger:
        logger.info("📊 Generating detection coverage visualizations...")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # (a) Per-class detection recall
    class_names = [YOLO_CLASS_NAMES.get(i, f'Class {i}') for i in range(6)]
    recalls = [results['per_class_recall'].get(i, 0) * 100 for i in range(6)]

    colors = ['green' if r >= 80 else 'orange' if r >= 60 else 'red' for r in recalls]

    axes[0, 0].barh(class_names, recalls, color=colors, alpha=0.7)
    axes[0, 0].set_xlabel('Detection Recall (%)')
    axes[0, 0].set_title('(a) Per-Class Detection Recall')
    axes[0, 0].axvline(x=80, color='green', linestyle='--', alpha=0.5, label='Target: 80%')
    axes[0, 0].legend()
    axes[0, 0].grid(axis='x', alpha=0.3)

    # (b) Coverage distribution across images
    coverages = [img['coverage'] * 100 for img in results['coverage_per_image']]

    axes[0, 1].hist(coverages, bins=20, color='skyblue', edgecolor='black', alpha=0.7)
    axes[0, 1].axvline(x=100, color='green', linestyle='--', linewidth=2, label='100% coverage')
    axes[0, 1].axvline(x=np.mean(coverages), color='red', linestyle='--', linewidth=2, 
                    label=f'Mean: {np.mean(coverages):.1f}%')
    axes[0, 1].set_xlabel('Detection Coverage (%)')
    axes[0, 1].set_ylabel('Number of Images')
    axes[0, 1].set_title('(b) Detection Coverage Distribution')
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)

    # (c) Detected vs Missed (pie chart)
    detected = results['detected']
    missed = results['missed']

    axes[1, 0].pie([detected, missed], 
                labels=[f'Detected\n{detected}\n({detected/(detected+missed)*100:.1f}%)',
                        f'Missed\n{missed}\n({missed/(detected+missed)*100:.1f}%)'],
                colors=['#06A77D', '#D62828'],
                autopct='',
                startangle=90,
                textprops={'fontsize': 11, 'weight': 'bold'})
    axes[1, 0].set_title('(c) Overall Detection Coverage')

    # (d) Number of missed detections per image
    missed_counts = [img['missed'] for img in results['coverage_per_image']]
    missed_hist = Counter(missed_counts)

    x = sorted(missed_hist.keys())
    y = [missed_hist[k] for k in x]

    axes[1, 1].bar(x, y, color='coral', alpha=0.7, edgecolor='black')
    axes[1, 1].set_xlabel('Number of Missed Detections per Image')
    axes[1, 1].set_ylabel('Number of Images')
    axes[1, 1].set_title('(d) Distribution of Missed Detections')
    axes[1, 1].grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_dir / 'detection_coverage_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()

    if logger:
        logger.info(f"✅ Saved: {save_dir / 'detection_coverage_analysis.png'}")
    
# === Classifier Training Function ===
def train_classifier(
    train_dataset,
    val_dataset=None,
    device='cuda',
    epochs=100,
    batch_size=8,
    lr=1e-4,
    save_dir='checkpoints',
    model_name='tf_efficientnetv2_b0',
    num_classes=6,
    grad_accum_steps=2,
    run_path=None,
    logger=None
):
    """
    Memory-efficient training function with AMP + gradient accumulation.
    Automatically skips training if model already exists.
    Now includes loss plotting and run settings export.
    """

    from torch.cuda.amp import autocast, GradScaler

    ensure_dir(save_dir)
    model_path_final = os.path.join(save_dir, "model_final.pth")

    # ===== Save Run Settings =====
    run_settings = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_name": model_name,
        "num_classes": num_classes,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": lr,
        "grad_accum_steps": grad_accum_steps,
        "device": device,
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset) if val_dataset else 0,
        "optimizer": "AdamW",
        "weight_decay": 1e-4,
        "loss_function": "FocalLoss",
        "focal_gamma": 2.0,
    }
    
    settings_path = os.path.join(save_dir, "run_settings.json")
    with open(settings_path, 'w') as f:
        json.dump(run_settings, f, indent=4)
    logger.info(f"💾 Run settings saved to: {settings_path}")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True) if val_dataset else None

    model = FeatureClassifier(model_name=model_name, num_classes=num_classes, pretrained=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    
    # ✅ Calculate class weights
    all_labels = [label for _, label in train_dataset]
    class_counts = Counter(all_labels)
    total_samples = sum(class_counts.values())
    
    # Inverse frequency weighting
    class_weights = torch.tensor([
       total_samples / (num_classes * class_counts[i]) if class_counts[i] > 0 else 1.0 
       for i in range(num_classes)
    ]).to(device)
    #class_weights = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.2, 1.2]).to(device)
    logger.info(f"📊 Class distribution: {dict(class_counts)}")
    logger.info(f"⚖️ Class weights: {class_weights.tolist()}")
    
    # Save class info to settings
    run_settings["class_distribution"] = dict(class_counts)
    run_settings["class_weights"] = class_weights.tolist()
    with open(settings_path, 'w') as f:
        json.dump(run_settings, f, indent=4)
    
    #crit = torch.nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    crit = FocalLoss(alpha=class_weights, gamma=2.0)
    scaler = GradScaler()

    best_acc = 0.0
    
    # ===== Loss History Tracking =====
    train_losses = []
    val_losses = []
    val_accs = []
    
    logger.info(f"🚀 Starting training with {model_name} for {epochs} epochs (batch={batch_size}, accum={grad_accum_steps}) on {device}")

    for ep in range(1, epochs + 1):
        model.train()
        running_loss, n_samples = 0.0, 0
        t0 = time.time()
        opt.zero_grad(set_to_none=True)

        for step, (imgs, labels) in enumerate(train_loader):
            imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)

            # Mixed precision forward
            with autocast():
                logits = model(imgs)
                loss = crit(logits, labels) / grad_accum_steps

            # Backward
            scaler.scale(loss).backward()

            if (step + 1) % grad_accum_steps == 0 or (step + 1 == len(train_loader)):
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)

            running_loss += loss.item() * imgs.size(0) * grad_accum_steps
            n_samples += imgs.size(0)

        train_loss = running_loss / max(1, n_samples)
        train_losses.append(train_loss)
        
        torch.cuda.synchronize()
        peak_mem = torch.cuda.max_memory_allocated() / (1024 ** 2)
        torch.cuda.reset_peak_memory_stats()
        t1 = time.time()

        # ===== Validation =====
        if val_loader is not None:
            model.eval()
            total, correct, val_loss_total = 0, 0, 0.0
            with torch.no_grad(), autocast():
                for imgs, labels in val_loader:
                    imgs, labels = imgs.to(device), labels.to(device)
                    logits = model(imgs)
                    loss = crit(logits, labels)
                    val_loss_total += loss.item() * imgs.size(0)
                    total += labels.size(0)
                    correct += (logits.argmax(dim=1) == labels).sum().item()

            val_loss = val_loss_total / max(1, total)
            val_acc = correct / max(1, total)
            val_losses.append(val_loss)
            val_accs.append(val_acc)
        else:
            val_loss, val_acc = 0.0, 0.0
            val_losses.append(0.0)
            val_accs.append(0.0)

        logger.info(
            f"[Epoch {ep:03d}/{epochs}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc*100:.2f}% | "
            f"Peak Mem: {peak_mem:.1f} MB | "
            f"Time: {(t1 - t0):.1f}s"
        )

        # Save best model
        if val_acc > best_acc:
            best_acc = val_acc
            ckpt_path = os.path.join(save_dir, f"classifier_best_epoch{ep}.pth")
            save_checkpoint(model, opt, ep, ckpt_path)
            os.system(f"cp -rf {ckpt_path} {model_path_final}")
            os.system(f"rm -rf {ckpt_path}")
            logger.info(f"✅ Saved new best model (val_acc={val_acc:.4f}).")

    # ===== Plot Loss Curves =====
    logger.info("📊 Generating loss plots...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Train & Val Loss
    epochs_range = range(1, epochs + 1)
    ax1.plot(epochs_range, train_losses, 'b-', label='Train Loss', linewidth=2)
    if val_dataset:
        ax1.plot(epochs_range, val_losses, 'r-', label='Val Loss', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Training & Validation Loss', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Validation Accuracy
    if val_dataset:
        ax2.plot(epochs_range, [acc * 100 for acc in val_accs], 'g-', linewidth=2)
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('Accuracy (%)', fontsize=12)
        ax2.set_title('Validation Accuracy', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.axhline(y=best_acc*100, color='r', linestyle='--', alpha=0.5, label=f'Best: {best_acc*100:.2f}%')
        ax2.legend(fontsize=11)
    
    plt.tight_layout()
    loss_plot_path = os.path.join(save_dir, "training_curves.png")
    plt.savefig(loss_plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"✅ Loss curves saved to: {loss_plot_path}")
    
    # ===== Save Loss History to CSV =====
    loss_history_path = os.path.join(save_dir, "loss_history.csv")
    with open(loss_history_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Epoch', 'Train Loss', 'Val Loss', 'Val Accuracy'])
        for i in range(epochs):
            writer.writerow([i+1, train_losses[i], val_losses[i], val_accs[i]])
    logger.info(f"💾 Loss history saved to: {loss_history_path}")
    
    # ===== Update Final Results in Settings =====
    run_settings["best_val_accuracy"] = float(best_acc)
    run_settings["final_train_loss"] = float(train_losses[-1])
    run_settings["final_val_loss"] = float(val_losses[-1]) if val_dataset else None
    run_settings["training_completed"] = True
    with open(settings_path, 'w') as f:
        json.dump(run_settings, f, indent=4)

    # === Mark training complete ===
    if run_path:
        os.system(f"touch {run_path}/train_classifier_completed")
    logger.info("🏁 Training completed successfully.")

    return model
    
class FeatureClassifier(nn.Module):
    """
    Unified lightweight feature classifier supporting:
      - Vision Transformer (ViT)
      - EfficientNet
      - MobileNet
    via timm backbone.
    Saves evaluation results (accuracy, loss, FPS) to both CSV and JSON.

    Args:
        model_name: name of timm backbone (e.g. 'vit_tiny_patch16_224', 'efficientnet_b0', 'mobilenetv3_small_100')
        num_classes: number of output classes
        pretrained: load pretrained ImageNet weights
        img_size: input resolution (e.g., 224 for ViT, 640 for YOLO-like)
        run_path: base experiment folder for saving metrics/logs
    """

    def __init__(self, model_name='vit_tiny_patch16_224', num_classes=6, pretrained=True, img_size=224, run_path="./runs"):
        super().__init__()
        self.model_name = model_name
        self.num_classes = num_classes
        self.img_size = img_size
        self.run_path = Path(run_path)
        self.metrics_dir = self.run_path / "metrics"
        self.metrics_dir.mkdir(parents=True, exist_ok=True)

        if TIMM_AVAILABLE:
            print(f"✅ Loading backbone from timm: {model_name}")
            self.net = timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes)
        else:
            import torchvision.models as models
            print("⚠️ timm not found. Falling back to torchvision.resnet18.")
            self.net = models.resnet18(pretrained=pretrained)
            self.net.fc = nn.Linear(self.net.fc.in_features, num_classes)

    def forward(self, x):
        return self.net(x)

    # =============================
    #        EVALUATION
    # =============================
    def evaluate(self, dataloader, device='cuda', save_results=True):
        """
        Evaluate classification model and log metrics.
        Returns dict with accuracy, avg loss, and FPS.
        """
        self.eval()
        self.to(device)
        criterion = nn.CrossEntropyLoss()

        total_loss, total_correct, total_samples = 0.0, 0, 0
        t_start = time.time()

        with torch.no_grad():
            for imgs, labels in dataloader:
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = self(imgs)
                loss = criterion(outputs, labels)
                total_loss += loss.item() * imgs.size(0)
                preds = outputs.argmax(dim=1)
                total_correct += (preds == labels).sum().item()
                total_samples += imgs.size(0)

        elapsed = time.time() - t_start
        fps = total_samples / elapsed if elapsed > 0 else 0
        acc = total_correct / total_samples
        avg_loss = total_loss / total_samples

        results = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "model_name": self.model_name,
            "num_classes": self.num_classes,
            "img_size": self.img_size,
            "accuracy": round(acc, 4),
            "avg_loss": round(avg_loss, 4),
            "fps": round(fps, 2),
            "samples_tested": total_samples
        }

        print(f"\n===== 🧾 Classifier Evaluation Summary =====")
        print(f"📊 Accuracy: {acc * 100:.2f}%")
        print(f"💥 Average Loss: {avg_loss:.4f}")
        print(f"⚡ FPS: {fps:.2f}")
        print("===========================================\n")

        if save_results:
            # JSON
            json_path = self.metrics_dir / f"classifier_eval_{self.model_name}_{datetime.now().strftime('%H%M%S')}.json"
            with open(json_path, "w") as jf:
                json.dump(results, jf, indent=2)

            # CSV (append mode)
            csv_path = self.metrics_dir / "classifier_eval_log.csv"
            csv_exists = csv_path.exists()
            with open(csv_path, "a", newline="") as cf:
                writer = csv.DictWriter(cf, fieldnames=list(results.keys()))
                if not csv_exists:
                    writer.writeheader()
                writer.writerow(results)

            print(f"✅ Results saved to:\n- {json_path}\n- {csv_path}")

        return results

class TwoStagePipeline:
    """
    End-to-end inference pipeline:
      1️⃣ YOLO detects solder joints.
      2️⃣ Extract crops from detections.
      3️⃣ Classifier classifies each crop.
    Returns structured predictions per image.
    """

    def __init__(self, detector: Optional[DetectorWrapper], classifier: FeatureClassifier, device: str = 'cuda'):
        self.detector = detector
        self.classifier = classifier.to(device)
        self.device = device

    @torch.no_grad()
    def infer_batch(self, imgs_rgb: List[np.ndarray], yolo_conf: float = 0.25, iou: float = 0.45,
                    crop_size: int = 224, visualize: bool = False, use_tta: bool = False, yolo_imgsz: int = 800):
        """
        Inference with optional Test-Time Augmentation (TTA).
        
        Args:
            use_tta: Enable TTA (horizontal flip, vertical flip, original) 
                    and average predictions for robustness
        """
        results_all = []

        if self.detector is None:
            raise RuntimeError("Detector not initialized in pipeline.")

        # Step 1: YOLO detection
        detections = self.detector.predict(imgs_rgb, conf=yolo_conf, iou=iou, imgsz=yolo_imgsz)

        # Step 2: Extract crops (NO augmentation during inference)
        crops_tensor, crop_classes = self.detector.extract_crops_from_detections(
            imgs_rgb, detections=detections, crop_size=crop_size, normalize=True, augment=False
        )

        if crops_tensor is None or len(crops_tensor) == 0:
            print("⚠️ No crops found – skipping Classifier inference.")
            return results_all

        # Step 3: Classifier inference with optional TTA
        self.classifier.eval()
        
        if use_tta:
            # Define TTA transforms
            tta_transforms = [
                transforms.Lambda(lambda x: x),  # Original
                # transforms.RandomHorizontalFlip(p=1.0),
                # transforms.RandomVerticalFlip(p=1.0),
            ]
            
            all_probs = []
            for tfm in tta_transforms:
                aug_crops = torch.stack([tfm(c) for c in crops_tensor])
                logits = self.classifier(aug_crops.to(self.device))
                probs = torch.softmax(logits, dim=-1)
                all_probs.append(probs)
            
            # Average predictions across TTA variants
            probs = torch.stack(all_probs).mean(dim=0).cpu().numpy()
        else:
            # Standard inference (no TTA)
            logits = self.classifier(crops_tensor.to(self.device))
            probs = torch.softmax(logits, dim=-1).cpu().numpy()

        # Step 4: Map results back per image
        idx = 0
        for img_i, dets in enumerate(detections):
            img_results = []
            for d in dets:
                if idx >= len(probs):
                    break
                x1, y1, x2, y2, yconf, ycls = d
                p = probs[idx]
                cls_pred = int(p.argmax())
                cls_score = float(p.max())
                img_results.append({
                    "bbox": (x1, y1, x2, y2),
                    "yolo_conf": yconf,
                    "yolo_cls": int(ycls),
                    "classifier_pred_cls": cls_pred,
                    "classifier_conf": cls_score
                })
                idx += 1
            results_all.append(img_results)

            if visualize and len(img_results) > 0:
                vis = imgs_rgb[img_i].copy()
                for r in img_results:
                    x1, y1, x2, y2 = map(int, r["bbox"])
                    label = f"Classifier:{r['classifier_pred_cls']} ({r['classifier_conf']:.2f})"
                    cv2.rectangle(vis, (x1,y1), (x2,y2), (0,255,0), 2)
                    cv2.putText(vis, label, (x1, y1-6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1)
                plt.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
                plt.axis("off")
                plt.show()

        return results_all
    
    
    def evaluate_pipeline(self, image_paths, iou_thresh=0.7, conf=0.25, save_dir=None, logger=None, img_size=320):
        """
        Evaluate the full YOLO + Classifier pipeline using YOLO ground-truth labels (.txt files).
        Produces:
        - YOLO mAP / recall / precision metrics
        - Classifier classification accuracy (per crop)
        - Combined FPS and latency
        """
        logger.info("[EVAL] Starting full pipeline evaluation with crop-level GT...")

        t0 = time.time()
        all_gt, all_pred = [], []
        total_images = len(image_paths)
        correct_pipeline, total_pipeline = 0, 0

        # =============================
        # 1️⃣ --- YOLO Stage (Detection) ---
        # =============================
        logger.info("[EVAL] Running YOLO evaluation for detection metrics...")
        yolo_metrics = self.detector.model.val(
            data=self.detector.model.overrides.get("data", None),
            conf=conf,
            iou=iou_thresh,
            device=self.device,
            plots=False,
            verbose=False
        )

        # Extract YOLO metrics correctly
        map50_95 = float(yolo_metrics.box.map)
        map50 = float(yolo_metrics.box.map50)
        map75 = float(yolo_metrics.box.map75)
        recall = float(yolo_metrics.box.r.mean())
        precision = float(yolo_metrics.box.p.mean())
        fps_yolo = 1000.0 / (yolo_metrics.speed['inference'] + 1e-9)
        latency_yolo = yolo_metrics.speed['inference']

        yolo_results = {
            "fps": fps_yolo,
            "latency_ms": latency_yolo,
            "mAP50": map50,
            "mAP75": map75,
            "mAP50_95": map50_95,
            "precision": precision,
            "recall": recall
        }

        logger.info(f"[YOLO] mAP50={map50:.3f}, mAP75={map75:.3f}, Recall={recall:.3f}, Precision={precision:.3f}")

        # =============================
        # 2️⃣ --- Classifier Stage (Classification) ---
        # =============================
        logger.info("[EVAL] Running Classifier classification on YOLO-detected crops...")

        self.classifier.eval()
        total_crops = 0
        matched_crops = 0

        for img_path in tqdm(image_paths, desc="Pipeline Eval", ncols=90):
            try:
                # --- Load GT label file ---
                label_path = str(img_path).replace("/images/", "/labels/").replace(".jpg", ".txt")
                if not os.path.exists(label_path):
                    continue

                with open(label_path, 'r') as f:
                    gt_classes = [int(line.strip().split()[0]) for line in f if line.strip()]
                if len(gt_classes) == 0:
                    continue

                # --- Run YOLO detection ---
                img_bgr = cv2.imread(str(img_path))
                if img_bgr is None:
                    continue
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                detections = self.detector.predict([img_rgb], conf=conf, iou=iou_thresh, imgsz=800)[0]

                if detections is None or len(detections) == 0:
                    continue

                # --- Extract crops ---
                crops_tensor, _ = self.detector.extract_crops_from_detections(
                    imgs_bgr=[img_rgb],
                    detections=[detections],
                    crop_size=img_size,
                    normalize=True
                )
                if crops_tensor is None or len(crops_tensor) == 0:
                    continue

                # --- classifier inference ---
                crops_tensor = crops_tensor.to(self.device)
                logits = self.classifier(crops_tensor)
                preds = logits.argmax(dim=1).cpu().numpy()

                # Load GT boxes with coordinates
                gt_boxes = []
                with open(label_path, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) < 5:
                            continue
                        cls = int(parts[0])
                        xc, yc, w, h = map(float, parts[1:5])
                        gt_boxes.append((cls, xc, yc, w, h))

                if len(gt_boxes) == 0:
                    continue

                # Match YOLO detections to GT boxes
                img_h, img_w = img_rgb.shape[:2]
                matched_pairs = match_detections_to_gt(detections, gt_boxes, img_w, img_h, iou_thresh=0.5)

                if len(matched_pairs) == 0:
                    continue

                # Extract matched predictions
                for gt_cls, crop_idx, iou in matched_pairs:
                    if crop_idx < len(preds):
                        all_gt.append(gt_cls)
                        all_pred.append(preds[crop_idx])
                        matched_crops += 1
                        if gt_cls == preds[crop_idx]:
                            correct_pipeline += 1
                        total_pipeline += 1

                # matched_crops += N
                # correct_pipeline += (np.array(gt_classes[:N]) == np.array(preds[:N])).sum()
                # total_pipeline += N
                total_crops += len(preds)

            except Exception as e:
                logger.warning(f"[WARN] Error evaluating {img_path}: {e}")
                continue
        
        for img_path in tqdm(image_paths[:5], desc="Debug"):  # Just 5 images
            label_path = str(img_path).replace("/images/", "/labels/").replace(".jpg", ".txt")
            
            # Load GT bboxes with classes
            gt_bboxes = []
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    cls = int(parts[0])
                    x_center, y_center, w, h = map(float, parts[1:5])
                    gt_bboxes.append((cls, x_center, y_center, w, h))
            
            # Load image
            img_bgr = cv2.imread(str(img_path))
            img_h, img_w = img_bgr.shape[:2]
            
            # Run YOLO detection
            detections = self.detector.predict([img_bgr], conf=conf, imgsz=800)[0]
            
            # Compare GT vs YOLO
            print(f"\nImage: {img_path}")
            print(f"GT has {len(gt_bboxes)} objects")
            print(f"YOLO detected {len(detections)} objects")
            
            # Visualize
            vis = img_bgr.copy()
            
            # Draw GT in GREEN
            for cls, xc, yc, w, h in gt_bboxes:
                x1 = int((xc - w/2) * img_w)
                y1 = int((yc - h/2) * img_h)
                x2 = int((xc + w/2) * img_w)
                y2 = int((yc + h/2) * img_h)
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(vis, f"GT:{cls}", (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            
            # Draw YOLO in RED
            for x1, y1, x2, y2, conf, cls in detections:
                cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
                cv2.putText(vis, f"YOLO:{int(cls)}", (int(x1), int(y1)-20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            
            cv2.imwrite(f"{save_dir}/debug_{Path(img_path).stem}.jpg", vis)
            
            # Check if classes match
            if len(gt_bboxes) == len(detections):
                for (gt_cls, *_), (*_, yolo_cls) in zip(gt_bboxes, detections):
                    if gt_cls != int(yolo_cls):
                        print(f"  ⚠️ Class mismatch: GT={gt_cls}, YOLO={int(yolo_cls)}")
                # --- Classification metrics ---
                if len(all_gt) > 0:
                    report = classification_report(all_gt, all_pred, output_dict=True, zero_division=0)
                    confmat = confusion_matrix(all_gt, all_pred)

                    classifier_results = {
                        "accuracy": report["accuracy"],
                        "macro_precision": report["macro avg"]["precision"],
                        "macro_recall": report["macro avg"]["recall"],
                        "macro_f1": report["macro avg"]["f1-score"]
                    }

                    logger.info(f"[Classifier] Acc={classifier_results['accuracy']*100:.2f}% | "
                                f"Precision={classifier_results['macro_precision']*100:.2f}% | "
                                f"Recall={classifier_results['macro_recall']*100:.2f}% | "
                                f"F1={classifier_results['macro_f1']*100:.2f}%")

                    if save_dir:
                        save_dir = Path(save_dir)
                        save_dir.mkdir(parents=True, exist_ok=True)
                        plt.figure(figsize=(8, 6))
                        sns.heatmap(confmat, annot=True, fmt="d", cmap="Blues")
                        plt.title("Classifier Confusion Matrix (Crop-level)")
                        plt.xlabel("Predicted")
                        plt.ylabel("True")
                        plt.tight_layout()
                        plt.savefig(save_dir / "classifier_confusion_matrix_crop_level.png")
                        plt.close()
                else:
                    classifier_results = None
                    logger.warning("[EVAL] No valid GT/pred pairs for classifier metrics.")

        # =============================
        # 3️⃣ --- Combined summary ---
        # =============================
        combined_acc = (correct_pipeline / total_pipeline) if total_pipeline > 0 else 0.0
        total_time = time.time() - t0
        fps_pipeline = total_images / total_time if total_time > 0 else 0.0
        latency_pipeline = 1000.0 / fps_pipeline if fps_pipeline > 0 else None

        metrics_summary = {
            "YOLO": yolo_results,
            "Classifier": classifier_results,
            "Combined_Accuracy": combined_acc,
            "FPS": fps_pipeline,
            "Latency_ms": latency_pipeline
        }

        if save_dir:
            with open(Path(save_dir) / "pipeline_eval_summary.json", "w") as f:
                json.dump(metrics_summary, f, indent=4)

        logger.info(f"[PIPELINE] Combined Acc={combined_acc*100:.2f}% | FPS={fps_pipeline:.2f}")
        logger.info("✅ Full pipeline evaluation completed successfully.")
        return metrics_summary


def compute_iou(box1, box2):
    x1, y1, x2, y2 = box1
    x1g, y1g, x2g, y2g = box2

    xi1 = max(x1, x1g)
    yi1 = max(y1, y1g)
    xi2 = min(x2, x2g)
    yi2 = min(y2, y2g)

    inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    area1 = (x2 - x1) * (y2 - y1)
    area2 = (x2g - x1g) * (y2g - y1g)
    union = area1 + area2 - inter

    return inter / union if union > 0 else 0


def extract_clean_crops_for_classifier(
    detector,
    image_paths,
    crop_size=224,
    yolo_ratio=1.0,   # proportion of YOLO crops
    yolo_conf_thresh=0.25,
    iou_thresh=0.5,
    normalize=True,
    logger=None
):
    """
    Extract clean crops (no padding/jitter) for training classifier.
    Combines YOLO detections (matched with GT) + GT boxes.

    Args:
        detector: DetectorWrapper (YOLO 2-class)
        image_paths: list of image paths
        crop_size: int, output crop size
        yolo_ratio: float, proportion of YOLO crops
        yolo_conf_thresh: float, min conf for YOLO
        iou_thresh: float, IoU threshold for matching
        normalize: bool, ImageNet normalization
        logger: optional logger

    Returns:
        crops_tensor: torch.Tensor [N, 3, crop_size, crop_size]
        crop_labels: list[int], GT defect class (0-5)
    """
    import torchvision.transforms as T
    import cv2
    import torch
    import random
    from tqdm import tqdm

    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    base_transform = T.Compose([T.ToTensor(), T.Resize((crop_size, crop_size), antialias=True)])
    aug_transform = T.Compose([T.Normalize(mean=mean, std=std) if normalize else T.Lambda(lambda x: x)])

    yolo_crops, yolo_labels = [], []
    gt_crops, gt_labels = [], []

    for img_path in tqdm(image_paths, desc="Extracting clean crops"):
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        h, w = img_bgr.shape[:2]

        # Load GT boxes
        label_path = str(img_path).replace("/images/", "/labels/").replace(".jpg", ".txt")
        if not os.path.exists(label_path):
            continue
        gt_boxes = []
        for line in open(label_path, 'r'):
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls = int(parts[0])
            xc, yc, bw, bh = map(float, parts[1:5])
            gt_boxes.append((cls, xc, yc, bw, bh))

        if len(gt_boxes) == 0:
            continue

        # YOLO predict
        yolo_dets = detector.predict([img_bgr], conf=yolo_conf_thresh, iou=0.5, imgsz=800)[0]
        if yolo_dets is not None and len(yolo_dets) > 0:
            for idx, det in enumerate(yolo_dets):
                x1, y1, x2, y2, conf, yolo_cls = det
                # Match GT by IoU
                best_iou, best_gt_cls = 0, None
                for gt_cls, xc, yc, bw, bh in gt_boxes:
                    gx1 = int((xc - bw/2) * w)
                    gy1 = int((yc - bh/2) * h)
                    gx2 = int((xc + bw/2) * w)
                    gy2 = int((yc + bh/2) * h)
                    iou = calculate_iou([x1,y1,x2,y2], [gx1,gy1,gx2,gy2])
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_cls = gt_cls
                if best_iou >= iou_thresh and best_gt_cls is not None:
                    # Clean crop: no padding/jitter
                    x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
                    crop = img_bgr[y1:y2, x1:x2]
                    if crop.size == 0:
                        continue
                    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                    crop_tensor = aug_transform(base_transform(crop_rgb))
                    yolo_crops.append(crop_tensor)
                    yolo_labels.append(best_gt_cls)

        # GT crops (clean)
        for gt_cls, xc, yc, bw, bh in gt_boxes:
            x1 = int((xc - bw/2) * w)
            y1 = int((yc - bh/2) * h)
            x2 = int((xc + bw/2) * w)
            y2 = int((yc + bh/2) * h)
            crop = img_bgr[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            crop_tensor = aug_transform(base_transform(crop_rgb))
            gt_crops.append(crop_tensor)
            gt_labels.append(gt_cls)

    # Mix YOLO & GT crops
    total_yolo, total_gt = len(yolo_crops), len(gt_crops)
    if total_yolo == 0 or total_gt == 0:
        if logger:
            logger.error("❌ No crops extracted!")
        return None, None

    # Adjust counts to match ratio
    if total_yolo / (total_yolo + total_gt) < yolo_ratio:
        n_yolo = total_yolo
        n_gt = int(total_yolo*(1-yolo_ratio)/yolo_ratio)
    else:
        n_gt = total_gt
        n_yolo = int(total_gt*yolo_ratio/(1-yolo_ratio))
    n_yolo, n_gt = min(n_yolo, total_yolo), min(n_gt, total_gt)

    y_idx = random.sample(range(total_yolo), n_yolo)
    g_idx = random.sample(range(total_gt), n_gt)
    mixed_crops = [yolo_crops[i] for i in y_idx] + [gt_crops[i] for i in g_idx]
    mixed_labels = [yolo_labels[i] for i in y_idx] + [gt_labels[i] for i in g_idx]

    combined = list(zip(mixed_crops, mixed_labels))
    random.shuffle(combined)
    mixed_crops, mixed_labels = zip(*combined)

    return torch.stack(mixed_crops), list(mixed_labels)