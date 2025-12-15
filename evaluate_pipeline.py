"""
Fixed evaluate_pipeline_with_coverage function.

Key fixes:
1. Add end-to-end accuracy metric (not just recall)
2. Fix matching logic when YOLO detects more objects than GT
3. Handle case where multiple YOLO boxes match same GT (one-to-one matching)
4. Properly count false positives (YOLO detections without GT match)
5. Use correct test images folder
6. Add TTA and Confusion-Aware Ensemble support
"""

import os
import cv2
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
from collections import Counter
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import json
import time
from confidence_cascading import CascadingConfig, ConfidenceCascadingPipeline


# ============================================================
# CONFUSION-AWARE ENSEMBLE CONFIGURATION
# ============================================================

CONFUSION_GROUPS = {
    'alignment': {
        'classes': [0, 2],           # bad_alignment, good_alignment
        'best_model': 'ConvNeXtV2',  # Best for this group (from analysis)
    },
    'solder': {
        'classes': [1, 3, 4],        # exc_solder, good_solder, poor_solder
        'best_model': 'DeiT',        # Best for this group
    },
    'spike': {
        'classes': [5],              # spike
        'best_model': 'DeiT',        # Best for this group
    }
}

# TTA Transforms
TTA_TRANSFORMS = ['original', 'hflip']


# ============================================================
# ENSEMBLE VOTING HELPER
# ============================================================

def ensemble_vote(all_probs, weights, ensemble_method='weighted', device='cuda'):
    """
    Combine predictions from multiple models using specified voting method.
    
    Args:
        all_probs: List of probability tensors [N, num_classes] from each model
        weights: Tensor of weights for each model (used only for 'weighted')
        ensemble_method: 'hard', 'soft', or 'weighted'
        device: Device for tensor operations
    
    Returns:
        final_probs: Combined probability tensor [N, num_classes]
        preds: Predicted class indices [N]
    """
    import torch
    
    if ensemble_method == 'hard':
        # Hard voting: majority vote on predicted classes
        preds_stack = torch.stack([p.argmax(dim=1) for p in all_probs], dim=1)  # [N, num_models]
        final_preds = torch.mode(preds_stack, dim=1)[0]  # [N]
        
        # Convert to one-hot probabilities for consistency
        num_classes = all_probs[0].size(1)
        final_probs = torch.zeros(len(final_preds), num_classes, device=device)
        final_probs.scatter_(1, final_preds.unsqueeze(1), 1.0)
        preds = final_preds.cpu().numpy()
        
    elif ensemble_method == 'soft':
        # Soft voting: simple average of probabilities (ignore weights)
        final_probs = torch.stack(all_probs).mean(dim=0)
        preds = final_probs.argmax(dim=1).cpu().numpy()
        
    else:  # weighted (default)
        # Weighted voting: weighted average of probabilities
        if weights is not None:
            stacked = torch.stack(all_probs, dim=0)
            # Ensure weights are normalized
            w = weights / weights.sum()
            final_probs = (stacked * w.view(-1, 1, 1)).sum(dim=0)
        else:
            # Fallback to soft if no weights
            final_probs = torch.stack(all_probs).mean(dim=0)
        preds = final_probs.argmax(dim=1).cpu().numpy()
    
    return final_probs, preds


# ============================================================
# TTA AND CONFUSION-AWARE FUNCTIONS
# ============================================================

def apply_tta_transforms(crops_tensor, transforms):
    """Apply TTA transforms to crops."""
    augmented = []
    
    for t in transforms:
        if t == 'original':
            augmented.append(crops_tensor)
        elif t == 'hflip':
            augmented.append(torch.flip(crops_tensor, dims=[3]))
        elif t == 'vflip':
            augmented.append(torch.flip(crops_tensor, dims=[2]))
        elif t == 'rotate90':
            augmented.append(torch.rot90(crops_tensor, k=1, dims=[2, 3]))
    
    return augmented


def predict_with_tta(model, crops_tensor, device, tta_transforms=['original', 'hflip']):
    """Predict with Test-Time Augmentation."""
    model.eval()
    all_probs = []
    
    augmented_crops = apply_tta_transforms(crops_tensor, tta_transforms)
    
    with torch.no_grad():
        for aug_crops in augmented_crops:
            logits = model(aug_crops.to(device))
            probs = torch.softmax(logits, dim=-1)
            all_probs.append(probs)
    
    avg_probs = torch.stack(all_probs).mean(dim=0)
    return avg_probs


def get_class_group(class_id, confusion_groups):
    """Get the group name for a class ID."""
    for group_name, group_info in confusion_groups.items():
        if class_id in group_info['classes']:
            return group_name
    return 'unknown'


def confusion_aware_ensemble_predict(
    crops_tensor,
    classifiers,
    classifier_names,
    weights,
    device,
    confusion_groups=None,
    use_tta=False,
    tta_transforms=['original', 'hflip']
):
    """
    Confusion-Aware Ensemble prediction.
    
    Logic:
    1. Get weighted ensemble prediction
    2. If top-2 predictions are in same confused group → use best model for that group
    3. Otherwise → use weighted ensemble
    
    Returns:
        predictions: numpy array of predicted classes
        confidences: numpy array of confidence scores  
        routes: list of routing decisions
        all_probs: dict of {model_name: probs} for analysis
    """
    if confusion_groups is None:
        confusion_groups = CONFUSION_GROUPS
    
    n_samples = crops_tensor.shape[0]
    
    # Get predictions from all models
    all_model_probs = {}
    probs_list = []
    
    with torch.no_grad():
        for clf, name in zip(classifiers, classifier_names):
            clf.eval()
            if use_tta:
                probs = predict_with_tta(clf, crops_tensor, device, tta_transforms)
            else:
                logits = clf(crops_tensor.to(device))
                probs = torch.softmax(logits, dim=-1)
            
            probs_list.append(probs)
            all_model_probs[name] = probs.cpu().numpy()
    
    # Calculate weighted ensemble probabilities
    if weights is not None:
        weights_tensor = torch.tensor(weights, device=device, dtype=torch.float32)
        weights_tensor = weights_tensor / weights_tensor.sum()
        stacked_probs = torch.stack(probs_list)
        weighted_probs = (stacked_probs * weights_tensor.view(-1, 1, 1)).sum(dim=0)
    else:
        weighted_probs = torch.stack(probs_list).mean(dim=0)
    
    weighted_probs_np = weighted_probs.cpu().numpy()
    
    # Make predictions with confusion-aware routing
    predictions = []
    confidences = []
    routes = []
    
    for i in range(n_samples):
        sample_probs = weighted_probs_np[i]
        
        # Get top-2 predictions
        top2_indices = sample_probs.argsort()[-2:][::-1]
        top1_class, top2_class = top2_indices[0], top2_indices[1]
        
        # Check if top-2 are in same confused group
        top1_group = get_class_group(top1_class, confusion_groups)
        top2_group = get_class_group(top2_class, confusion_groups)
        
        if top1_group == top2_group and top1_group != 'unknown':
            # Use best model for this group
            best_model = confusion_groups[top1_group]['best_model']
            
            if best_model in all_model_probs:
                group_probs = all_model_probs[best_model][i]
                pred_class = int(group_probs.argmax())
                pred_conf = float(group_probs.max())
                route = top1_group
            else:
                # Fallback to ensemble
                pred_class = int(top1_class)
                pred_conf = float(sample_probs.max())
                route = 'ensemble'
        else:
            # Different groups → use ensemble
            pred_class = int(top1_class)
            pred_conf = float(sample_probs.max())
            route = 'ensemble'
        
        predictions.append(pred_class)
        confidences.append(pred_conf)
        routes.append(route)
    
    return np.array(predictions), np.array(confidences), routes, all_model_probs


def cascading_predict(
    crops_tensor,
    classifiers,
    classifier_names,
    weights,
    device,
    high_conf=0.8,
    low_conf=0.5,
    use_tta=False,
    tta_transforms=['original', 'hflip']
):
    """
    Confidence Cascading prediction.
    
    Logic:
    1. Run first model (fastest) - if confidence >= high_conf → use it
    2. If confidence < high_conf → run ensemble
    3. If ensemble confidence < low_conf → flag for human review
    
    Returns:
        predictions: numpy array of predicted classes
        confidences: numpy array of confidence scores
        routes: list of routing decisions ('single_model', 'ensemble', 'human_review')
        route_times: dict of time spent in each route
    """
    import time
    
    n_samples = crops_tensor.shape[0]
    predictions = np.zeros(n_samples, dtype=int)
    confidences = np.zeros(n_samples)
    routes = []
    route_times = {'single_model': 0.0, 'ensemble': 0.0, 'human_review': 0.0}
    
    # Track which samples need ensemble
    needs_ensemble = []
    
    # Stage 1: Single model (fastest - use first classifier)
    stage1_start = time.time()
    with torch.no_grad():
        first_model = classifiers[0]
        first_model.eval()
        
        if use_tta:
            probs_single = predict_with_tta(first_model, crops_tensor, device, tta_transforms)
        else:
            logits = first_model(crops_tensor.to(device))
            probs_single = torch.softmax(logits, dim=-1)
        
        probs_single_np = probs_single.cpu().numpy()
    
    stage1_time = time.time() - stage1_start
    
    # Decide routing for each sample
    for i in range(n_samples):
        max_conf = probs_single_np[i].max()
        pred = probs_single_np[i].argmax()
        
        if max_conf >= high_conf:
            # High confidence → use single model
            predictions[i] = pred
            confidences[i] = max_conf
            routes.append('single_model')
            route_times['single_model'] += stage1_time / n_samples  # Approximate per-sample time
        else:
            needs_ensemble.append(i)
    
    # Stage 2: Ensemble for low-confidence samples
    if len(needs_ensemble) > 0:
        stage2_start = time.time()
        
        # Get crops that need ensemble
        ensemble_indices = torch.tensor(needs_ensemble, dtype=torch.long)
        ensemble_crops = crops_tensor[ensemble_indices]
        
        with torch.no_grad():
            all_probs = []
            for clf in classifiers:
                clf.eval()
                if use_tta:
                    probs = predict_with_tta(clf, ensemble_crops, device, tta_transforms)
                else:
                    logits = clf(ensemble_crops.to(device))
                    probs = torch.softmax(logits, dim=-1)
                all_probs.append(probs)
            
            # Weighted average
            if weights is not None:
                weights_tensor = torch.tensor(weights, device=device, dtype=torch.float32)
                weights_tensor = weights_tensor / weights_tensor.sum()
                stacked = torch.stack(all_probs)
                ensemble_probs = (stacked * weights_tensor.view(-1, 1, 1)).sum(dim=0)
            else:
                ensemble_probs = torch.stack(all_probs).mean(dim=0)
            
            ensemble_probs_np = ensemble_probs.cpu().numpy()
        
        stage2_time = time.time() - stage2_start
        time_per_sample = stage2_time / len(needs_ensemble)
        
        # Assign predictions
        for idx, orig_idx in enumerate(needs_ensemble):
            max_conf = ensemble_probs_np[idx].max()
            pred = ensemble_probs_np[idx].argmax()
            
            predictions[orig_idx] = pred
            confidences[orig_idx] = max_conf
            
            if max_conf >= low_conf:
                routes.append('ensemble')
                route_times['ensemble'] += time_per_sample
            else:
                routes.append('human_review')
                route_times['human_review'] += time_per_sample
    
    return predictions, confidences, routes, route_times

def calculate_iou(box1, box2):
    """Calculate IoU between two boxes [x1, y1, x2, y2]."""
    x1_min, y1_min, x1_max, y1_max = box1
    x2_min, y2_min, x2_max, y2_max = box2
    
    inter_x_min = max(x1_min, x2_min)
    inter_y_min = max(y1_min, y2_min)
    inter_x_max = min(x1_max, x2_max)
    inter_y_max = min(y1_max, y2_max)
    
    inter_area = max(0, inter_x_max - inter_x_min) * max(0, inter_y_max - inter_y_min)
    
    box1_area = (x1_max - x1_min) * (y1_max - y1_min)
    box2_area = (x2_max - x2_min) * (y2_max - y2_min)
    union_area = box1_area + box2_area - inter_area
    
    return inter_area / union_area if union_area > 0 else 0


def match_detections_to_gt_improved(yolo_dets, gt_boxes, img_w, img_h, iou_thresh=0.5, use_center_match=False, center_thresh=1.0):
    """
    Improved matching: One-to-one matching between YOLO detections and GT boxes.
    
    Args:
        yolo_dets: List of YOLO detections [x1, y1, x2, y2, conf, cls]
        gt_boxes: List of GT boxes [(cls, xc, yc, w, h), ...] in normalized coords
        img_w, img_h: Image dimensions
        iou_thresh: IoU threshold for matching
        use_center_match: If True, also consider center distance AND containment for matching
        center_thresh: Max distance (as fraction of GT box size) for center matching (default 1.0)
    
    Returns:
        matched_pairs: List of (gt_class, crop_idx, iou_score) for matched detections
        unmatched_det_indices: List of detection indices without GT match (false positives)
        unmatched_gt_indices: List of GT indices not detected (false negatives)
    """
    n_dets = len(yolo_dets)
    n_gts = len(gt_boxes)
    
    if n_dets == 0 or n_gts == 0:
        return [], list(range(n_dets)), list(range(n_gts))
    
    # Build score matrix (IoU or combined IoU + center distance)
    score_matrix = np.zeros((n_dets, n_gts))
    
    for det_idx, yolo_det in enumerate(yolo_dets):
        x1, y1, x2, y2 = yolo_det[:4]
        yolo_box = [x1, y1, x2, y2]
        det_cx = (x1 + x2) / 2
        det_cy = (y1 + y2) / 2
        
        for gt_idx, (gt_cls, xc, yc, w, h) in enumerate(gt_boxes):
            # Convert GT normalized coords to pixels
            gt_x1 = (xc - w/2) * img_w
            gt_y1 = (yc - h/2) * img_h
            gt_x2 = (xc + w/2) * img_w
            gt_y2 = (yc + h/2) * img_h
            gt_box = [gt_x1, gt_y1, gt_x2, gt_y2]
            
            gt_cx = xc * img_w
            gt_cy = yc * img_h
            gt_w_px = w * img_w
            gt_h_px = h * img_h
            
            # Calculate IoU
            iou = calculate_iou(yolo_box, gt_box)
            
            if use_center_match:
                # Check multiple conditions for matching:
                # 1. IoU >= threshold (standard)
                # 2. GT center is inside detection box (detection contains GT)
                # 3. Detection center is near GT center
                
                # Condition 2: GT center inside detection box
                gt_center_in_det = (x1 <= gt_cx <= x2) and (y1 <= gt_cy <= y2)
                
                # Condition 3: Detection center near GT center  
                center_dist_x = abs(det_cx - gt_cx) / (gt_w_px + 1e-6)
                center_dist_y = abs(det_cy - gt_cy) / (gt_h_px + 1e-6)
                center_dist = max(center_dist_x, center_dist_y)
                center_close = center_dist < center_thresh
                
                # Match if any condition is met
                if iou >= iou_thresh:
                    score_matrix[det_idx, gt_idx] = 1.0 + iou  # Prioritize IoU matches
                elif gt_center_in_det or center_close:
                    # Assign score based on how close centers are
                    score_matrix[det_idx, gt_idx] = max(0.1, 1.0 - center_dist * 0.5)
            else:
                if iou >= iou_thresh:
                    score_matrix[det_idx, gt_idx] = iou
    
    # Greedy matching (highest score first, one-to-one)
    matched_pairs = []
    used_dets = set()
    used_gts = set()
    
    # Flatten and sort by score descending
    score_flat = []
    for det_idx in range(n_dets):
        for gt_idx in range(n_gts):
            if score_matrix[det_idx, gt_idx] > 0:
                score_flat.append((score_matrix[det_idx, gt_idx], det_idx, gt_idx))
    
    score_flat.sort(reverse=True, key=lambda x: x[0])
    
    for score, det_idx, gt_idx in score_flat:
        if det_idx not in used_dets and gt_idx not in used_gts:
            gt_cls = gt_boxes[gt_idx][0]
            matched_pairs.append((gt_cls, det_idx, score))
            used_dets.add(det_idx)
            used_gts.add(gt_idx)
    
    unmatched_det_indices = [i for i in range(n_dets) if i not in used_dets]
    unmatched_gt_indices = [i for i in range(n_gts) if i not in used_gts]
    
    return matched_pairs, unmatched_det_indices, unmatched_gt_indices

def evaluate_pipeline_with_cascading(
    detector,
    classifiers,
    high_conf=0.8,
    low_conf=0.5,
    yolo_conf=0.25,
    yolo_iou=0.5,
    yolo_imgsz=800,
    crop_size=224,
    test_image_paths=None,
    save_dir=None,
    logger=None,
    label_root=None
):
    """
    Evaluate pipeline with cascading statistics.
    Includes:
    - Per-route accuracy (single_model, ensemble, human_review)
    - Overall accuracy & F1 on detected crops
    - End-to-end metrics on total GT: Precision, Recall, F1
    - Detected / Missed GT
    """

    config = CascadingConfig(
        high_confidence_threshold=high_conf,
        low_confidence_threshold=low_conf,
        yolo_conf = yolo_conf,
        yolo_iou = yolo_iou,
        yolo_imgsz = yolo_imgsz,
        crop_size = crop_size
    )

    pipeline = ConfidenceCascadingPipeline(
        detector=detector,
        classifiers=classifiers,
        config=config,
        device='cuda',
        logger=logger
    )

    # --- Count total GT automatically ---
    total_gt = 0
    if label_root is not None:
        from pathlib import Path
        label_root = Path(label_root)
        for img_path in test_image_paths:
            label_path = Path(img_path).relative_to(img_path.parent.parent)
            label_path = label_root / label_path.name.replace(".jpg", ".txt")
            if label_path.exists():
                with open(label_path, 'r') as f:
                    total_gt += sum(1 for line in f if line.strip())
    pipeline.total_gt_objects = total_gt

    # --- Run evaluation ---
    results = pipeline.evaluate_with_cascading(test_image_paths, save_dir)

    # --- Extract routing statistics ---
    routing_stats = results.get("routing_statistics", {})
    per_route_acc = results.get("per_route_accuracy", {})
    overall_acc = results.get('overall_accuracy', 0)
    overall_f1 = results.get('overall_f1', 0)
    total_evaluated = results.get('total_evaluated', 0)

    # --- TP / FP_class / FN_bbox for end-to-end ---
    TP = 0             # correct detection + correct classify
    FP_class = 0       # correct bbox but classifier wrong
    FN_bbox = 0        # GT bbox missed by YOLO

    for route, data in per_route_acc.items():
        if isinstance(data, dict) and 'correct' in data and 'total' in data:
            route_total = data['total']
            correct = data['correct']
            TP += correct
            FP_class += (route_total - correct)  # classifier wrong on detected bbox

    if total_gt:
        FN_bbox = total_gt - (TP + FP_class)   # YOLO completely missed

    # End-to-end metrics
    precision = TP / (TP + FP_class) if (TP + FP_class) > 0 else 0
    recall_bbox = TP / total_gt if total_gt > 0 else 0           # recall considering YOLO miss
    recall_class = TP / (TP + FP_class) if (TP + FP_class) > 0 else 0  # recall considering detected bboxes only
    f1_end2end = 2 * precision * recall_bbox / (precision + recall_bbox) if (precision + recall_bbox) > 0 else 0

    # --- Print nicely ---
    print("\n=== Cascading Evaluation Results ===\n")

    print("Routing Statistics:")
    if routing_stats:
        for route, count in routing_stats.items():
            print(f"  Route '{route}': {count} crops")
    else:
        print("  No routing statistics available.")

    print("\nPer-Route Accuracy:")
    if per_route_acc:
        for route, acc in per_route_acc.items():
            if isinstance(acc, dict) and 'accuracy' in acc:
                print(f"  Route '{route}': {acc['accuracy']*100:.2f}% ({acc['correct']}/{acc['total']} crops)")
            else:
                print(f"  Route '{route}': {acc}")
    else:
        print("  No per-route accuracy available.")

    print("\nOverall Metrics (on detected crops):")
    print(f"  Overall Accuracy : {overall_acc*100:.2f}% ({total_evaluated} crops evaluated)")
    print(f"  Overall F1 Score : {overall_f1:.4f}")

    if total_gt:
        print("\nEnd-to-End Metrics (on total GT objects):")
        print(f"  Total GT Objects : {total_gt}")
        print(f"  True Positive    : {TP}")
        print(f"  Classifier Wrong : {FP_class}")
        print(f"  YOLO Missed BBox : {FN_bbox}")
        print(f"  Precision        : {precision*100:.2f}% (only on detected bboxes)")
        print(f"  Recall (YOLO+Classifier) : {recall_bbox*100:.2f}%")
        print(f"  Recall (classifier only) : {recall_class*100:.2f}%")
        print(f"  F1 Score         : {f1_end2end:.4f}")
    else:
        print("\nEnd-to-End Metrics: Total GT unknown (pass label_root to count)")

    return results

def evaluate_pipeline_with_coverage(
    pipeline, 
    test_images, 
    conf=0.35, 
    iou=0.5, 
    save_dir=None, 
    logger=None, 
    img_size=224, 
    gt_labels_root=None,
    class_names=None,
    split='test',
    yolo_num_classes=2,
    yolo_imgsz=800,
    use_center_match=False,
    use_tta=False,
    tta_transforms=None,
    use_confusion_aware=False,
    confusion_groups=None,
    use_cascading=False,
    cascading_high_conf=0.8,
    cascading_low_conf=0.5
):
    """
    Enhanced pipeline evaluation with proper metrics.
    
    Key improvements:
    1. End-to-end accuracy (not just recall)
    2. One-to-one matching between detections and GT
    3. False positive tracking
    4. Per-class breakdown
    5. TTA (Test-Time Augmentation) support
    6. Confusion-Aware Ensemble support
    7. Confidence Cascading support (single_model → ensemble → human_review)
    
    Args:
        pipeline: TwoStagePipeline or EnsemblePipeline
        test_images: List of test image paths (should be from 6-class dataset for classifier eval)
        conf: YOLO confidence threshold
        iou: IoU threshold for matching
        save_dir: Directory to save results
        logger: Logger instance
        img_size: Crop size for classifier
        gt_labels_root: Path to 6-class GT labels (if different from image paths)
        class_names: Dict mapping class idx to name
        split: Which split to use for GT labels ('test', 'valid', 'train')
        yolo_num_classes: Number of YOLO classes (2 or 6)
                         - 1: YOLO detects bbox only, classifier does 6-class
                         - 2: YOLO detects component/solder, classifier does 6-class
                         - 6: YOLO detects 6 classes directly, classifier refines
        yolo_imgsz: YOLO inference image size (should match training size, e.g., 800)
        use_tta: Enable Test-Time Augmentation
        tta_transforms: List of TTA transforms (default: ['original', 'hflip'])
        use_confusion_aware: Enable Confusion-Aware routing
        confusion_groups: Dict defining confused groups and best models
        use_cascading: Enable Confidence Cascading (single → ensemble → human_review)
        cascading_high_conf: High confidence threshold for single model (default: 0.8)
        cascading_low_conf: Low confidence threshold for human review (default: 0.5)
    
    Returns:
        Comprehensive results dict
    """
    # Default TTA transforms
    if tta_transforms is None:
        tta_transforms = TTA_TRANSFORMS
    
    # Default confusion groups
    if confusion_groups is None:
        confusion_groups = CONFUSION_GROUPS
    
    if class_names is None:
        class_names = {
            0: 'bad_alignment',
            1: 'exc_solder', 
            2: 'good_alignment',
            3: 'good_solder',
            4: 'poor_solder',
            5: 'spike'
        }
    
    if save_dir:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
    
    # Build evaluation mode string
    eval_mode = "Standard"
    if use_tta:
        eval_mode += " + TTA"
    if use_confusion_aware:
        eval_mode += " + Confusion-Aware"
    if use_cascading:
        eval_mode += " + Cascading"
    
    if logger:
        logger.info("=" * 60)
        logger.info("🔍 ENHANCED PIPELINE EVALUATION v2")
        logger.info("=" * 60)
        logger.info(f"   Test images: {len(test_images)}")
        logger.info(f"   Split: {split}")
        logger.info(f"   YOLO mode: {yolo_num_classes}-class, imgsz={yolo_imgsz}")
        logger.info(f"   YOLO conf: {conf}, IoU thresh: {iou}")
        logger.info(f"   Classifier crop size: {img_size}")
        if gt_labels_root:
            logger.info(f"   GT labels from: {gt_labels_root}/{split}/labels/")
    
    # =============================
    # Metrics accumulators
    # =============================
    # Detection stage
    total_gt_objects = 0
    detected_gt_objects = 0  # GT objects that YOLO found
    false_positive_detections = 0  # YOLO detections without GT match
    
    # Classification stage (on matched detections only)
    correct_classifications = 0
    total_classifications = 0  # = detected_gt_objects
    
    # For comparison: baseline (no TTA, no confusion-aware, no cascading)
    correct_baseline = 0
    
    # Per-class tracking
    per_class_stats = {i: {'gt': 0, 'detected': 0, 'correct': 0} for i in range(6)}
    
    # For confusion matrix
    all_gt_labels = []
    all_pred_labels = []
    all_pred_baseline = []  # For comparison
    
    # Routing statistics (for confusion-aware)
    routing_stats = {group: {'count': 0, 'correct': 0} for group in CONFUSION_GROUPS}
    routing_stats['ensemble'] = {'count': 0, 'correct': 0}
    
    # Cascading statistics
    cascading_stats = {
        'single_model': {'count': 0, 'correct': 0, 'time': 0.0},
        'ensemble': {'count': 0, 'correct': 0, 'time': 0.0},
        'human_review': {'count': 0, 'correct': 0, 'time': 0.0}
    }
    
    # Timing for FPS calculation
    total_inference_time = 0.0
    num_images_processed = 0
    
    # Detailed timing breakdown
    total_detection_time = 0.0
    total_classification_time = 0.0
    total_crops_extracted = 0
    
    # Get ensemble method from pipeline
    ensemble_method = getattr(pipeline, 'ensemble_method', 'weighted')
    pipeline_weights = getattr(pipeline, 'weights', None)
    
    # Log settings
    if logger:
        logger.info(f"   Evaluation mode: {eval_mode}")
        logger.info(f"   Ensemble method: {ensemble_method}")
        if pipeline_weights is not None:
            weights_str = ', '.join([f'{w:.3f}' for w in pipeline_weights.cpu().numpy()])
            logger.info(f"   Ensemble weights: [{weights_str}]")
        if use_tta:
            logger.info(f"   TTA transforms: {tta_transforms}")
        if use_confusion_aware:
            logger.info(f"   Confusion groups: {list(confusion_groups.keys())}")
        if use_cascading:
            logger.info(f"   Cascading thresholds: high={cascading_high_conf}, low={cascading_low_conf}")
    
    # =============================
    # Process each image
    # =============================
    for img_path in tqdm(test_images, desc="Evaluating pipeline", ncols=90):
        try:
            # --- Load image ---
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                if logger:
                    logger.warning(f"Cannot read: {img_path}")
                continue
            h, w = img_bgr.shape[:2]
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            
            # Start timing for this image
            start_time = time.time()
            
            # --- Find GT label file ---
            if gt_labels_root:
                img_name = os.path.basename(str(img_path))
                # Use specified split folder
                label_path = os.path.join(gt_labels_root, split, "labels", 
                                         img_name.replace(".jpg", ".txt"))
                # Fallback: try other common folder names
                if not os.path.exists(label_path):
                    # Try alternative naming (valid vs validation)
                    alt_splits = {
                        'test': ['test'],
                        'valid': ['valid', 'val', 'validation'],
                        'train': ['train']
                    }
                    for alt_name in alt_splits.get(split, [split]):
                        alt_path = os.path.join(gt_labels_root, alt_name, "labels",
                                               img_name.replace(".jpg", ".txt"))
                        if os.path.exists(alt_path):
                            label_path = alt_path
                            break
            else:
                label_path = str(img_path).replace("/images/", "/labels/").replace(".jpg", ".txt")
            
            if not os.path.exists(label_path):
                continue
            
            # --- Parse GT boxes ---
            gt_boxes = []
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cls = int(parts[0])
                        xc, yc, bw, bh = map(float, parts[1:5])
                        gt_boxes.append((cls, xc, yc, bw, bh))
            
            if len(gt_boxes) == 0:
                continue
            
            total_gt_objects += len(gt_boxes)
            for gt_cls, _, _, _, _ in gt_boxes:
                per_class_stats[gt_cls]['gt'] += 1
            
            # --- Run YOLO detection (with timing) ---
            detection_start = time.time()
            detections = pipeline.detector.predict([img_rgb], conf=conf, iou=iou, imgsz=yolo_imgsz)[0]
            detection_time = time.time() - detection_start
            total_detection_time += detection_time
            
            if detections is None or len(detections) == 0:
                # All GT objects missed
                continue
            
            # --- Match detections to GT (one-to-one) ---
            matched_pairs, unmatched_dets, unmatched_gts = match_detections_to_gt_improved(
                detections, gt_boxes, w, h, iou_thresh=iou, 
                use_center_match=use_center_match
            )
            
            detected_gt_objects += len(matched_pairs)
            false_positive_detections += len(unmatched_dets)
            
            # Update per-class detection stats
            for gt_cls, det_idx, iou_score in matched_pairs:
                per_class_stats[gt_cls]['detected'] += 1
            
            if len(matched_pairs) == 0:
                continue
            
            # --- Extract crops for matched detections only ---
            # Get indices of matched detections
            matched_det_indices = [det_idx for _, det_idx, _ in matched_pairs]
            matched_detections = [detections[i] for i in matched_det_indices]
            
            # --- Get predictions based on YOLO mode ---
            if yolo_num_classes == 6:
                # YOLO 6-class mode: YOLO already predicts 6 classes
                # Option A: Use YOLO predictions directly
                # Option B: Use classifier to refine (if available)
                
                # Get YOLO's class predictions for matched detections
                yolo_preds = [int(matched_detections[i][5]) for i in range(len(matched_detections))]
                
                # Check if classifier is available for refinement
                has_classifier = (hasattr(pipeline, 'classifiers') and pipeline.classifiers) or \
                                (hasattr(pipeline, 'classifier') and pipeline.classifier)
                
                if has_classifier:
                    # Extract crops for classifier refinement
                    crops_tensor, _ = pipeline.detector.extract_crops_from_detections(
                        imgs_bgr=[img_rgb],
                        detections=[matched_detections],
                        crop_size=img_size,
                        normalize=True
                    )
                    
                    if crops_tensor is not None and len(crops_tensor) > 0:
                        # Get classifier predictions
                        with torch.no_grad():
                            if hasattr(pipeline, 'classifiers') and pipeline.classifiers:
                                all_probs = []
                                for model in pipeline.classifiers:
                                    model.eval()
                                    logits = model(crops_tensor.to(pipeline.device))
                                    probs = torch.softmax(logits, dim=-1)
                                    all_probs.append(probs)
                                
                                weights = getattr(pipeline, 'weights', None)
                                ensemble_method = getattr(pipeline, 'ensemble_method', 'weighted')
                                final_probs, classifier_preds = ensemble_vote(
                                    all_probs, weights, ensemble_method, pipeline.device
                                )
                            else:
                                pipeline.classifier.eval()
                                logits = pipeline.classifier(crops_tensor.to(pipeline.device))
                                classifier_preds = logits.argmax(dim=1).cpu().numpy()
                        
                        # Use classifier predictions (can also combine with YOLO if desired)
                        preds = classifier_preds
                        del crops_tensor
                        torch.cuda.empty_cache()
                    else:
                        # Fallback to YOLO predictions if crops failed
                        preds = np.array(yolo_preds)
                else:
                    # No classifier - use YOLO predictions directly
                    preds = np.array(yolo_preds)
            
            elif yolo_num_classes == 2:
                # YOLO 2-class mode: Must use classifier for 6-class prediction
                crops_tensor, _ = pipeline.detector.extract_crops_from_detections(
                    imgs_bgr=[img_rgb],
                    detections=[matched_detections],
                    crop_size=img_size,
                    normalize=True
                )
                
                if crops_tensor is None or len(crops_tensor) == 0:
                    continue
                
                # Track number of crops
                total_crops_extracted += len(crops_tensor)
                
                # --- Classifier inference (with timing) ---
                classification_start = time.time()
                with torch.no_grad():
                    if hasattr(pipeline, 'classifiers') and pipeline.classifiers:
                        # EnsemblePipeline with TTA, Confusion-Aware, and Cascading support
                        classifier_names = getattr(pipeline, 'classifier_names', 
                                                  [f'model_{i}' for i in range(len(pipeline.classifiers))])
                        weights = getattr(pipeline, 'weights', None)
                        weights_list = weights.tolist() if weights is not None else None
                        
                        if use_cascading:
                            # Use Confidence Cascading (single → ensemble → human_review)
                            preds, confs, routes, route_times = cascading_predict(
                                crops_tensor,
                                pipeline.classifiers,
                                classifier_names,
                                weights_list,
                                pipeline.device,
                                high_conf=cascading_high_conf,
                                low_conf=cascading_low_conf,
                                use_tta=use_tta,
                                tta_transforms=tta_transforms
                            )
                            
                            # Update cascading stats
                            for i, route in enumerate(routes):
                                gt_cls = matched_pairs[i][0] if i < len(matched_pairs) else -1
                                cascading_stats[route]['count'] += 1
                                if preds[i] == gt_cls:
                                    cascading_stats[route]['correct'] += 1
                            
                            # Accumulate route times
                            for route, t in route_times.items():
                                cascading_stats[route]['time'] += t
                            
                            # Get baseline (full ensemble) for comparison
                            all_probs_baseline = []
                            for model in pipeline.classifiers:
                                model.eval()
                                logits = model(crops_tensor.to(pipeline.device))
                                probs = torch.softmax(logits, dim=-1)
                                all_probs_baseline.append(probs)
                            
                            ensemble_method = getattr(pipeline, 'ensemble_method', 'weighted')
                            _, preds_baseline = ensemble_vote(
                                all_probs_baseline, weights, ensemble_method, pipeline.device
                            )
                        
                        elif use_tta or use_confusion_aware:
                            # Use TTA and/or Confusion-Aware ensemble
                            preds, confs, routes, _ = confusion_aware_ensemble_predict(
                                crops_tensor,
                                pipeline.classifiers,
                                classifier_names,
                                weights_list,
                                pipeline.device,
                                confusion_groups=confusion_groups if use_confusion_aware else None,
                                use_tta=use_tta,
                                tta_transforms=tta_transforms
                            )
                            
                            # Also get baseline predictions for comparison
                            all_probs_baseline = []
                            for model in pipeline.classifiers:
                                model.eval()
                                logits = model(crops_tensor.to(pipeline.device))
                                probs = torch.softmax(logits, dim=-1)
                                all_probs_baseline.append(probs)
                            
                            ensemble_method = getattr(pipeline, 'ensemble_method', 'weighted')
                            _, preds_baseline = ensemble_vote(
                                all_probs_baseline, weights, ensemble_method, pipeline.device
                            )
                            
                            # Update routing stats
                            for i, route in enumerate(routes):
                                gt_cls = matched_pairs[i][0] if i < len(matched_pairs) else -1
                                if route in routing_stats:
                                    routing_stats[route]['count'] += 1
                                    if preds[i] == gt_cls:
                                        routing_stats[route]['correct'] += 1
                        else:
                            # Standard ensemble - respect ensemble_method
                            all_probs = []
                            for model in pipeline.classifiers:
                                model.eval()
                                logits = model(crops_tensor.to(pipeline.device))
                                probs = torch.softmax(logits, dim=-1)
                                all_probs.append(probs)
                            
                            # Get ensemble method from pipeline (default: weighted)
                            ensemble_method = getattr(pipeline, 'ensemble_method', 'weighted')
                            
                            # Use helper function for voting
                            final_probs, preds = ensemble_vote(
                                all_probs, weights, ensemble_method, pipeline.device
                            )
                            
                            preds_baseline = preds  # Same as main predictions
                            routes = [ensemble_method] * len(preds)
                    else:
                        # TwoStagePipeline (single classifier)
                        if use_tta:
                            probs = predict_with_tta(pipeline.classifier, crops_tensor, 
                                                    pipeline.device, tta_transforms)
                            preds = probs.argmax(dim=1).cpu().numpy()
                        else:
                            pipeline.classifier.eval()
                            logits = pipeline.classifier(crops_tensor.to(pipeline.device))
                            preds = logits.argmax(dim=1).cpu().numpy()
                        preds_baseline = preds
                        routes = ['single'] * len(preds)
                
                # End classification timing
                classification_time = time.time() - classification_start
                total_classification_time += classification_time
                
                # Cleanup
                del crops_tensor
                torch.cuda.empty_cache()
            else:
                crops_tensor, _ = pipeline.detector.extract_crops_from_detections(
                    imgs_bgr=[img_rgb],
                    detections=[matched_detections],
                    crop_size=img_size,
                    normalize=True
                )

                if crops_tensor is None or len(crops_tensor) == 0:
                    continue

                with torch.no_grad():
                    if hasattr(pipeline, 'classifiers') and pipeline.classifiers:
                        all_probs = []
                        for model in pipeline.classifiers:
                            model.eval()
                            logits = model(crops_tensor.to(pipeline.device))
                            probs = torch.softmax(logits, dim=-1)
                            all_probs.append(probs)

                        weights = getattr(pipeline, 'weights', None)
                        ensemble_method = getattr(pipeline, 'ensemble_method', 'weighted')
                        final_probs, preds = ensemble_vote(
                            all_probs, weights, ensemble_method, pipeline.device
                        )
                    else:
                        pipeline.classifier.eval()
                        logits = pipeline.classifier(crops_tensor.to(pipeline.device))
                        preds = logits.argmax(dim=1).cpu().numpy()

                # Cleanup
                del crops_tensor
                torch.cuda.empty_cache()

            # --- Evaluate classifications ---
            # Ensure preds_baseline exists
            if 'preds_baseline' not in dir() or preds_baseline is None:
                preds_baseline = preds
            
            for i, (gt_cls, det_idx, iou_score) in enumerate(matched_pairs):
                if i < len(preds):
                    pred_cls = preds[i]
                    total_classifications += 1
                    all_gt_labels.append(gt_cls)
                    all_pred_labels.append(pred_cls)
                    
                    # Track baseline for comparison
                    if i < len(preds_baseline):
                        all_pred_baseline.append(preds_baseline[i])
                        if preds_baseline[i] == gt_cls:
                            correct_baseline += 1
                    
                    if gt_cls == pred_cls:
                        correct_classifications += 1
                        per_class_stats[gt_cls]['correct'] += 1
            
            # End timing for this image
            total_inference_time += time.time() - start_time
            num_images_processed += 1
            
        except Exception as e:
            if logger:
                logger.warning(f"Error on {img_path}: {e}")
            torch.cuda.empty_cache()
            continue
    
    # =============================
    # Calculate final metrics
    # =============================
    
    # Detection recall = % of GT objects detected
    detection_recall = detected_gt_objects / total_gt_objects if total_gt_objects > 0 else 0
    
    # Detection precision = matched / (matched + false positives)
    total_yolo_detections = detected_gt_objects + false_positive_detections
    detection_precision = detected_gt_objects / total_yolo_detections if total_yolo_detections > 0 else 0
    
    # Classification accuracy = correct / total matched (on detected objects only)
    classifier_accuracy = correct_classifications / total_classifications if total_classifications > 0 else 0
    baseline_accuracy = correct_baseline / total_classifications if total_classifications > 0 else 0
    
    # Improvement from TTA/Confusion-Aware
    improvement = (classifier_accuracy - baseline_accuracy) * 100
    
    # End-to-end recall = % of GT objects correctly detected AND classified
    end_to_end_recall = correct_classifications / total_gt_objects if total_gt_objects > 0 else 0
    
    # End-to-end precision = correct / all YOLO detections
    end_to_end_precision = correct_classifications / total_yolo_detections if total_yolo_detections > 0 else 0
    
    # F1 scores
    detection_f1 = 2 * detection_precision * detection_recall / (detection_precision + detection_recall) if (detection_precision + detection_recall) > 0 else 0
    end_to_end_f1 = 2 * end_to_end_precision * end_to_end_recall / (end_to_end_precision + end_to_end_recall) if (end_to_end_precision + end_to_end_recall) > 0 else 0
    
    # Bottleneck analysis
    detection_loss = 1 - detection_recall  # % objects lost at detection
    classification_loss = detection_recall - end_to_end_recall  # % objects lost at classification
    
    if detection_loss > classification_loss:
        bottleneck = 'detection'
    else:
        bottleneck = 'classification'
    
    # FPS calculation
    fps = num_images_processed / total_inference_time if total_inference_time > 0 else 0
    avg_time_per_image = total_inference_time / num_images_processed if num_images_processed > 0 else 0
    
    # Detailed timing breakdown
    detection_fps = num_images_processed / total_detection_time if total_detection_time > 0 else 0
    detection_latency_ms = total_detection_time / num_images_processed * 1000 if num_images_processed > 0 else 0
    detection_time_pct = total_detection_time / total_inference_time * 100 if total_inference_time > 0 else 0
    
    classification_fps = total_crops_extracted / total_classification_time if total_classification_time > 0 else 0
    classification_latency_ms = total_classification_time / total_crops_extracted * 1000 if total_crops_extracted > 0 else 0
    classification_time_pct = total_classification_time / total_inference_time * 100 if total_inference_time > 0 else 0
    
    # Other time (matching, preprocessing, etc.)
    other_time = total_inference_time - total_detection_time - total_classification_time
    other_time_pct = other_time / total_inference_time * 100 if total_inference_time > 0 else 0
    
    # Routing statistics (for confusion-aware)
    routing_accuracy = {}
    if use_confusion_aware:
        for route, stats in routing_stats.items():
            if stats['count'] > 0:
                routing_accuracy[route] = {
                    'count': stats['count'],
                    'correct': stats['correct'],
                    'accuracy': stats['correct'] / stats['count'],
                    'percentage': stats['count'] / total_classifications * 100 if total_classifications > 0 else 0
                }
    
    # Cascading statistics
    cascading_accuracy = {}
    cascading_latency_savings = 0.0
    if use_cascading:
        total_cascading_time = sum(s['time'] for s in cascading_stats.values())
        
        for route, stats in cascading_stats.items():
            if stats['count'] > 0:
                cascading_accuracy[route] = {
                    'count': stats['count'],
                    'correct': stats['correct'],
                    'accuracy': stats['correct'] / stats['count'],
                    'percentage': stats['count'] / total_classifications * 100 if total_classifications > 0 else 0,
                    'avg_time_ms': stats['time'] / stats['count'] * 1000 if stats['count'] > 0 else 0
                }
        
        # Calculate latency savings compared to always running full ensemble
        # Assume single_model is ~4x faster than ensemble (1 model vs 4 models)
        single_count = cascading_stats['single_model']['count']
        ensemble_count = cascading_stats['ensemble']['count'] + cascading_stats['human_review']['count']
        
        if total_classifications > 0:
            # If we had run full ensemble for everything
            baseline_time = total_classifications  # normalized units
            # With cascading: single_model takes 1/4 time, ensemble takes full time
            cascading_time = single_count * 0.25 + ensemble_count * 1.0
            cascading_latency_savings = (1 - cascading_time / baseline_time) * 100 if baseline_time > 0 else 0
    
    # Per-class recall
    per_class_recall = {}
    per_class_end_to_end = {}
    for cls_id, stats in per_class_stats.items():
        if stats['gt'] > 0:
            per_class_recall[class_names[cls_id]] = {
                'detection_recall': stats['detected'] / stats['gt'],
                'classification_accuracy': stats['correct'] / stats['detected'] if stats['detected'] > 0 else 0,
                'end_to_end_recall': stats['correct'] / stats['gt'],
                'gt_count': stats['gt'],
                'detected': stats['detected'],
                'correct': stats['correct']
            }
    
    # =============================
    # Compile results
    # =============================
    results = {
        'detection_stage': {
            'recall': detection_recall,
            'precision': detection_precision,
            'f1': detection_f1,
            'total_gt': total_gt_objects,
            'detected': detected_gt_objects,
            'missed': total_gt_objects - detected_gt_objects,
            'false_positives': false_positive_detections
        },
        'classification_stage': {
            'accuracy': classifier_accuracy,
            'baseline_accuracy': baseline_accuracy,
            'improvement': improvement,
            'correct': correct_classifications,
            'total': total_classifications
        },
        'end_to_end': {
            'recall': end_to_end_recall,
            'precision': end_to_end_precision,
            'f1': end_to_end_f1,
            'accuracy': end_to_end_recall,  # Same as recall for detection task
            'bottleneck': bottleneck,
            'detection_loss_pct': detection_loss * 100,
            'classification_loss_pct': classification_loss * 100
        },
        'speed': {
            'total': {
                'fps': fps,
                'avg_time_per_image_ms': avg_time_per_image * 1000,
                'total_time_seconds': total_inference_time,
                'images_processed': num_images_processed
            },
            'detection': {
                'fps': detection_fps,
                'latency_ms': detection_latency_ms,
                'total_time_seconds': total_detection_time,
                'time_percentage': detection_time_pct
            },
            'classification': {
                'fps': classification_fps,
                'latency_per_crop_ms': classification_latency_ms,
                'total_time_seconds': total_classification_time,
                'time_percentage': classification_time_pct,
                'total_crops': total_crops_extracted
            },
            'other': {
                'total_time_seconds': other_time,
                'time_percentage': other_time_pct
            }
        },
        'evaluation_mode': {
            'use_tta': use_tta,
            'tta_transforms': tta_transforms if use_tta else None,
            'use_confusion_aware': use_confusion_aware,
            'routing_statistics': routing_accuracy if use_confusion_aware else None,
            'use_cascading': use_cascading,
            'cascading_statistics': cascading_accuracy if use_cascading else None,
            'cascading_latency_savings_pct': cascading_latency_savings if use_cascading else None
        },
        'per_class': per_class_recall
    }
    
    # =============================
    # Print summary
    # =============================
    if logger:
        logger.info("\n" + "=" * 70)
        logger.info("📊 PIPELINE EVALUATION RESULTS")
        logger.info("=" * 70)
        logger.info(f"   Mode: {eval_mode}")
        
        logger.info("\n🔍 STAGE 1: DETECTION (YOLO)")
        logger.info(f"   Recall:     {detection_recall*100:.2f}% ({detected_gt_objects}/{total_gt_objects} GT objects)")
        logger.info(f"   Precision:  {detection_precision*100:.2f}% ({detected_gt_objects}/{total_yolo_detections} detections)")
        logger.info(f"   F1 Score:   {detection_f1*100:.2f}%")
        logger.info(f"   False Positives: {false_positive_detections}")
        
        logger.info("\n🎯 STAGE 2: CLASSIFICATION")
        logger.info(f"   Accuracy:   {classifier_accuracy*100:.2f}% ({correct_classifications}/{total_classifications} crops)")
        
        # Show improvement from TTA/Confusion-Aware
        if use_tta or use_confusion_aware:
            logger.info(f"\n🔄 TTA/CONFUSION-AWARE COMPARISON:")
            logger.info(f"   Baseline Accuracy:    {baseline_accuracy*100:.2f}%")
            logger.info(f"   Enhanced Accuracy:    {classifier_accuracy*100:.2f}%")
            logger.info(f"   Improvement:          {improvement:+.2f}%")
        
        # Show routing statistics
        if use_confusion_aware and routing_accuracy:
            logger.info(f"\n🔀 ROUTING STATISTICS:")
            for route, stats in routing_accuracy.items():
                logger.info(f"   {route}: {stats['count']} ({stats['percentage']:.1f}%) - Acc: {stats['accuracy']*100:.2f}%")
        
        # Show cascading statistics
        if use_cascading and cascading_accuracy:
            logger.info(f"\n⏱️  CASCADING STATISTICS:")
            for route, stats in cascading_accuracy.items():
                logger.info(f"   {route}: {stats['count']} ({stats['percentage']:.1f}%) - Acc: {stats['accuracy']*100:.2f}% - Avg: {stats['avg_time_ms']:.1f}ms")
            logger.info(f"\n   💨 LATENCY SAVINGS: {cascading_latency_savings:.1f}%")
            logger.info(f"      (Compared to always running full ensemble)")
        
        logger.info("\n📈 END-TO-END METRICS")
        logger.info(f"   Recall:     {end_to_end_recall*100:.2f}% (GT objects correctly detected + classified)")
        logger.info(f"   Precision:  {end_to_end_precision*100:.2f}%")
        logger.info(f"   F1 Score:   {end_to_end_f1*100:.2f}%")
        
        logger.info("\n⚡ SPEED BREAKDOWN")
        logger.info(f"   {'Component':<20} {'FPS':>10} {'Latency':>12} {'Time':>10} {'%Total':>8}")
        logger.info(f"   {'-'*60}")
        logger.info(f"   {'Detection (YOLO)':<20} {detection_fps:>10.2f} {detection_latency_ms:>9.1f} ms {total_detection_time:>9.2f}s {detection_time_pct:>7.1f}%")
        logger.info(f"   {'Classification':<20} {classification_fps:>10.2f} {classification_latency_ms:>9.1f} ms {total_classification_time:>9.2f}s {classification_time_pct:>7.1f}%")
        logger.info(f"   {'Other (matching...)':<20} {'-':>10} {'-':>12} {other_time:>9.2f}s {other_time_pct:>7.1f}%")
        logger.info(f"   {'-'*60}")
        logger.info(f"   {'TOTAL':<20} {fps:>10.2f} {avg_time_per_image*1000:>9.1f} ms {total_inference_time:>9.2f}s {100:>7.1f}%")
        logger.info(f"\n   📊 Stats: {num_images_processed} images, {total_crops_extracted} crops ({total_crops_extracted/num_images_processed:.1f} crops/img)")
        
        logger.info("\n⚠️  BOTTLENECK ANALYSIS")
        logger.info(f"   Detection loss:      {detection_loss*100:.2f}% of GT objects")
        logger.info(f"   Classification loss: {classification_loss*100:.2f}% of GT objects")
        logger.info(f"   PRIMARY BOTTLENECK:  {bottleneck.upper()}")
        
        if bottleneck == 'detection':
            logger.info(f"\n   🔴 Detection is limiting performance!")
            logger.info(f"      → Max possible end-to-end recall: {detection_recall*100:.2f}%")
            logger.info(f"      → Recommendations:")
            logger.info(f"         - Lower YOLO confidence threshold")
            logger.info(f"         - Use multi-scale inference")
            logger.info(f"         - Add more training data for rare classes")
        else:
            logger.info(f"\n   🟡 Classification is limiting performance!")
            logger.info(f"      → Detection is good ({detection_recall*100:.2f}%)")
            logger.info(f"      → Classifier accuracy: {classifier_accuracy*100:.2f}%")
            logger.info(f"      → Recommendations:")
            logger.info(f"         - Use ensemble models")
            logger.info(f"         - Improve training data quality")
            logger.info(f"         - Try confidence cascading")
        
        logger.info("\n📊 PER-CLASS BREAKDOWN")
        logger.info("-" * 85)
        logger.info(f"{'Class':<20} {'GT':>6} {'Det':>6} {'Det%':>8} {'Cls Acc%':>9} {'Correct':>8} {'E2E%':>8}")
        logger.info("-" * 85)
        for cls_name, stats in sorted(per_class_recall.items(), key=lambda x: x[1]['gt_count'], reverse=True):
            cls_acc = stats['classification_accuracy'] * 100
            logger.info(f"{cls_name:<20} {stats['gt_count']:>6} {stats['detected']:>6} "
                       f"{stats['detection_recall']*100:>7.1f}% {cls_acc:>8.1f}% {stats['correct']:>8} "
                       f"{stats['end_to_end_recall']*100:>7.1f}%")
        logger.info("-" * 85)
        
        logger.info("=" * 70 + "\n")
    
    # =============================
    # Save results and plots
    # =============================
    if save_dir:
        save_path = Path(save_dir)
        
        # Save JSON results
        with open(save_path / 'pipeline_evaluation.json', 'w') as f:
            json.dump(results, f, indent=2)
        
        # Confusion matrix
        if len(all_gt_labels) > 0:
            cm = confusion_matrix(all_gt_labels, all_pred_labels, labels=list(range(6)))
            plt.figure(figsize=(10, 8))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                       xticklabels=[class_names[i] for i in range(6)],
                       yticklabels=[class_names[i] for i in range(6)])
            plt.title('Classification Confusion Matrix\n(On Detected Objects Only)')
            plt.xlabel('Predicted')
            plt.ylabel('Ground Truth')
            plt.tight_layout()
            plt.savefig(save_path / 'confusion_matrix.png', dpi=300)
            plt.close()
        
        # Waterfall chart
        _plot_waterfall(results, save_path, logger)
        
        # Per-class bar chart
        _plot_per_class_breakdown(per_class_recall, save_path, logger)
        
        if logger:
            logger.info(f"✅ Results saved to: {save_path}")
    
    return results


def _plot_waterfall(results, save_path, logger):
    """Enhanced waterfall chart showing where objects are lost."""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    stages = ['GT Objects\n(100%)', 'After Detection\n(YOLO)', 'After Classification\n(End-to-End)']
    
    detection_recall = results['detection_stage']['recall'] * 100
    end_to_end_recall = results['end_to_end']['recall'] * 100
    
    values = [100, detection_recall, end_to_end_recall]
    colors = ['#2ecc71', '#f39c12', '#e74c3c']  # Green, Orange, Red
    
    bars = ax.bar(stages, values, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    
    # Annotations
    for i, (bar, val) in enumerate(zip(bars, values)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 2,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=14, weight='bold')
        
        if i > 0:
            loss = values[i-1] - val
            ax.text(bar.get_x() + bar.get_width()/2., height/2,
                   f'Lost: {loss:.1f}%', ha='center', va='center', 
                   fontsize=11, color='white', weight='bold')
    
    # Bottleneck annotation
    bottleneck = results['end_to_end']['bottleneck']
    bottleneck_idx = 1 if bottleneck == 'detection' else 2
    ax.annotate('⚠️ BOTTLENECK', 
               xy=(bottleneck_idx, values[bottleneck_idx]), 
               xytext=(bottleneck_idx, values[bottleneck_idx] + 12),
               arrowprops=dict(arrowstyle='->', color='red', lw=2),
               fontsize=12, color='red', weight='bold', ha='center')
    
    ax.set_ylabel('Percentage of GT Objects (%)', fontsize=12)
    ax.set_title('Pipeline Performance: Where Are Defects Lost?', fontsize=14, weight='bold')
    ax.set_ylim([0, 115])
    ax.grid(axis='y', alpha=0.3)
    
    # Add metrics text
    det_prec = results['detection_stage']['precision'] * 100
    cls_acc = results['classification_stage']['accuracy'] * 100
    e2e_f1 = results['end_to_end']['f1'] * 100
    
    textstr = f"Detection Precision: {det_prec:.1f}%\nClassifier Accuracy: {cls_acc:.1f}%\nEnd-to-End F1: {e2e_f1:.1f}%"
    ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=10,
           verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(save_path / 'pipeline_waterfal.png', dpi=300, bbox_inches='tight')
    plt.close()


def _plot_per_class_breakdown(per_class_stats, save_path, logger):
    """Bar chart showing per-class performance."""
    fig, ax = plt.subplots(figsize=(14, 6))
    
    classes = list(per_class_stats.keys())
    detection_recalls = [per_class_stats[c]['detection_recall'] * 100 for c in classes]
    classifier_accs = [per_class_stats[c]['classification_accuracy'] * 100 for c in classes]
    e2e_recalls = [per_class_stats[c]['end_to_end_recall'] * 100 for c in classes]
    gt_counts = [per_class_stats[c]['gt_count'] for c in classes]
    
    x = np.arange(len(classes))
    width = 0.25
    
    bars1 = ax.bar(x - width, detection_recalls, width, label='Detection Recall', color='#3498db', alpha=0.8)
    bars2 = ax.bar(x, classifier_accs, width, label='Classifier Accuracy', color='#2ecc71', alpha=0.8)
    bars3 = ax.bar(x + width, e2e_recalls, width, label='End-to-End Recall', color='#e74c3c', alpha=0.8)
    
    # Add GT count labels
    for i, (bar, count) in enumerate(zip(bars1, gt_counts)):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 1,
               f'n={count}', ha='center', va='bottom', fontsize=9)
    
    ax.set_ylabel('Percentage (%)', fontsize=12)
    ax.set_xlabel('Defect Class', fontsize=12)
    ax.set_title('Per-Class Performance Breakdown', fontsize=14, weight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=15, ha='right')
    ax.legend(loc='lower right')
    ax.set_ylim([0, 115])
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path / 'per_class_breakdown.png', dpi=300, bbox_inches='tight')
    plt.close()


def visualize_pipeline_predictions(
    pipeline,
    test_images,
    gt_labels_root,
    save_dir,
    conf=0.35,
    iou=0.5,
    img_size=224,
    max_images=None,
    class_names=None,
    logger=None,
    split='test',
    yolo_num_classes=2,
    yolo_imgsz=800,
    use_center_match=False  # NEW: Use center-based matching
):
    """
    Visualize each test image with:
    - YOLO bounding boxes (color-coded by detection status)
    - Classifier predictions
    - Ground truth labels
    
    Args:
        pipeline: TwoStagePipeline or EnsemblePipeline
        test_images: List of test image paths
        gt_labels_root: Path to GT labels
        save_dir: Directory to save visualizations
        conf: YOLO confidence threshold
        iou: IoU threshold
        img_size: Crop size for classifier
        max_images: Maximum number of images to visualize (None = all)
        class_names: Dict mapping class idx to name
        logger: Logger instance
        split: Which split to use for GT labels ('test', 'valid', 'train')
        yolo_num_classes: Number of YOLO classes (2 or 6)
    """
    if class_names is None:
        class_names = {
            0: 'bad_alignment',
            1: 'exc_solder', 
            2: 'good_alignment',
            3: 'good_solder',
            4: 'poor_solder',
            5: 'spike'
        }
    
    # Short names for display
    short_names = {
        0: 'bad_align',
        1: 'exc_sold',
        2: 'good_align',
        3: 'good_sold',
        4: 'poor_sold',
        5: 'spike'
    }
    
    vis_dir = Path(save_dir) / 'visualizations'
    vis_dir.mkdir(parents=True, exist_ok=True)
    
    # Color scheme
    COLORS = {
        'correct': (0, 255, 0),      # Green - correct prediction
        'wrong': (0, 0, 255),         # Red - wrong prediction
        'false_positive': (255, 165, 0),  # Orange - no GT match
        'gt_missed': (128, 128, 128),     # Gray - GT not detected
    }
    
    if max_images is not None:
        test_images = test_images[:max_images]
    
    if logger:
        logger.info(f"📸 Visualizing {len(test_images)} images...")
    
    summary_stats = {'correct': 0, 'wrong': 0, 'false_positive': 0, 'missed': 0}
    
    for img_idx, img_path in enumerate(tqdm(test_images, desc="Visualizing", ncols=90)):
        try:
            # Load image
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                continue
            h, w = img_bgr.shape[:2]
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            
            # Create visualization canvas
            vis_img = img_bgr.copy()
            
            # Find GT label file using specified split
            img_name = os.path.basename(str(img_path))
            label_path = os.path.join(gt_labels_root, split, "labels", 
                                     img_name.replace(".jpg", ".txt"))
            # Fallback: try alternative folder names
            if not os.path.exists(label_path):
                alt_splits = {
                    'test': ['test'],
                    'valid': ['valid', 'val', 'validation'],
                    'train': ['train']
                }
                for alt_name in alt_splits.get(split, [split]):
                    alt_path = os.path.join(gt_labels_root, alt_name, "labels",
                                           img_name.replace(".jpg", ".txt"))
                    if os.path.exists(alt_path):
                        label_path = alt_path
                        break
            
            # Parse GT boxes
            gt_boxes = []
            if os.path.exists(label_path):
                with open(label_path, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            cls = int(parts[0])
                            xc, yc, bw, bh = map(float, parts[1:5])
                            gt_boxes.append((cls, xc, yc, bw, bh))
            
            # Run YOLO detection
            detections = pipeline.detector.predict([img_rgb], conf=conf, iou=iou, imgsz=yolo_imgsz)[0]
            
            if detections is None:
                detections = []
            
            # Match detections to GT
            matched_pairs, unmatched_dets, unmatched_gts = match_detections_to_gt_improved(
                detections, gt_boxes, w, h, iou_thresh=iou,
                use_center_match=use_center_match
            )
            
            # Create mapping: det_idx -> (gt_cls, iou_score)
            det_to_gt = {det_idx: (gt_cls, iou_score) for gt_cls, det_idx, iou_score in matched_pairs}
            
            # Get predictions for all detections
            preds = []
            pred_confs = []
            
            if len(detections) > 0:
                if yolo_num_classes == 6:
                    # YOLO 6-class mode
                    yolo_preds = [int(det[5]) for det in detections]
                    yolo_confs = [float(det[4]) for det in detections]
                    
                    # Check if classifier available for refinement
                    has_classifier = (hasattr(pipeline, 'classifiers') and pipeline.classifiers) or \
                                    (hasattr(pipeline, 'classifier') and pipeline.classifier)
                    
                    if has_classifier:
                        crops_tensor, _ = pipeline.detector.extract_crops_from_detections(
                            imgs_bgr=[img_rgb],
                            detections=[detections],
                            crop_size=img_size,
                            normalize=True
                        )
                        
                        if crops_tensor is not None and len(crops_tensor) > 0:
                            with torch.no_grad():
                                if hasattr(pipeline, 'classifiers') and pipeline.classifiers:
                                    all_probs = []
                                    for model in pipeline.classifiers:
                                        model.eval()
                                        logits = model(crops_tensor.to(pipeline.device))
                                        probs = torch.softmax(logits, dim=-1)
                                        all_probs.append(probs)
                                    
                                    weights = getattr(pipeline, 'weights', None)
                                    ensemble_method = getattr(pipeline, 'ensemble_method', 'weighted')
                                    final_probs, preds = ensemble_vote(
                                        all_probs, weights, ensemble_method, pipeline.device
                                    )
                                    pred_confs = final_probs.max(dim=1)[0].cpu().numpy()
                                else:
                                    pipeline.classifier.eval()
                                    logits = pipeline.classifier(crops_tensor.to(pipeline.device))
                                    probs = torch.softmax(logits, dim=-1)
                                    preds = probs.argmax(dim=1).cpu().numpy()
                                    pred_confs = probs.max(dim=1)[0].cpu().numpy()
                        else:
                            preds = np.array(yolo_preds)
                            pred_confs = np.array(yolo_confs)
                    else:
                        # No classifier - use YOLO predictions
                        preds = np.array(yolo_preds)
                        pred_confs = np.array(yolo_confs)
                else:
                    # YOLO 2-class mode - must use classifier
                    crops_tensor, _ = pipeline.detector.extract_crops_from_detections(
                        imgs_bgr=[img_rgb],
                        detections=[detections],
                        crop_size=img_size,
                        normalize=True
                    )
                    
                    if crops_tensor is not None and len(crops_tensor) > 0:
                        with torch.no_grad():
                            if hasattr(pipeline, 'classifiers') and pipeline.classifiers:
                                all_probs = []
                                for model in pipeline.classifiers:
                                    model.eval()
                                    logits = model(crops_tensor.to(pipeline.device))
                                    probs = torch.softmax(logits, dim=-1)
                                    all_probs.append(probs)
                                
                                weights = getattr(pipeline, 'weights', None)
                                ensemble_method = getattr(pipeline, 'ensemble_method', 'weighted')
                                final_probs, preds = ensemble_vote(
                                    all_probs, weights, ensemble_method, pipeline.device
                                )
                                pred_confs = final_probs.max(dim=1)[0].cpu().numpy()
                            else:
                                pipeline.classifier.eval()
                                logits = pipeline.classifier(crops_tensor.to(pipeline.device))
                                probs = torch.softmax(logits, dim=-1)
                                preds = probs.argmax(dim=1).cpu().numpy()
                                pred_confs = probs.max(dim=1)[0].cpu().numpy()
            
            # Draw detections
            for det_idx, det in enumerate(detections):
                x1, y1, x2, y2, yolo_conf, yolo_cls = det
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                
                if det_idx in det_to_gt:
                    # Matched detection
                    gt_cls, iou_score = det_to_gt[det_idx]
                    pred_cls = preds[det_idx] if det_idx < len(preds) else -1
                    pred_conf = pred_confs[det_idx] if det_idx < len(pred_confs) else 0
                    
                    if pred_cls == gt_cls:
                        color = COLORS['correct']
                        status = "✓"
                        summary_stats['correct'] += 1
                    else:
                        color = COLORS['wrong']
                        status = "✗"
                        summary_stats['wrong'] += 1
                    
                    # Draw box
                    cv2.rectangle(vis_img, (x1, y1), (x2, y2), color, 2)
                    
                    # Label: Pred / GT
                    pred_name = short_names.get(pred_cls, str(pred_cls))
                    gt_name = short_names.get(gt_cls, str(gt_cls))
                    label = f"{status} P:{pred_name}({pred_conf:.2f}) GT:{gt_name}"
                    
                    # Background for text
                    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                    cv2.rectangle(vis_img, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
                    cv2.putText(vis_img, label, (x1 + 2, y1 - 4), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
                    
                else:
                    # False positive (no GT match)
                    color = COLORS['false_positive']
                    pred_cls = preds[det_idx] if det_idx < len(preds) else -1
                    pred_conf = pred_confs[det_idx] if det_idx < len(pred_confs) else 0
                    pred_name = short_names.get(pred_cls, str(pred_cls))
                    
                    cv2.rectangle(vis_img, (x1, y1), (x2, y2), color, 2)
                    label = f"FP P:{pred_name}({pred_conf:.2f})"
                    
                    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                    cv2.rectangle(vis_img, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
                    cv2.putText(vis_img, label, (x1 + 2, y1 - 4),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
                    summary_stats['false_positive'] += 1
            
            # Draw missed GT boxes (dashed)
            for gt_idx in unmatched_gts:
                gt_cls, xc, yc, bw, bh = gt_boxes[gt_idx]
                gt_x1 = int((xc - bw/2) * w)
                gt_y1 = int((yc - bh/2) * h)
                gt_x2 = int((xc + bw/2) * w)
                gt_y2 = int((yc + bh/2) * h)
                
                # Draw dashed rectangle for missed GT
                color = COLORS['gt_missed']
                _draw_dashed_rect(vis_img, (gt_x1, gt_y1), (gt_x2, gt_y2), color, 2)
                
                gt_name = short_names.get(gt_cls, str(gt_cls))
                label = f"MISSED GT:{gt_name}"
                cv2.putText(vis_img, label, (gt_x1, gt_y1 - 4),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
                summary_stats['missed'] += 1
            
            # Add legend
            _add_legend(vis_img, COLORS)
            
            # Save
            save_path = vis_dir / f"{img_name.replace('.jpg', '_vis.jpg')}"
            cv2.imwrite(str(save_path), vis_img)
            
            # Cleanup
            torch.cuda.empty_cache()
            
        except Exception as e:
            if logger:
                logger.warning(f"Error visualizing {img_path}: {e}")
            continue
    
    if logger:
        logger.info(f"✅ Visualizations saved to: {vis_dir}")
        logger.info(f"   Summary: ✓ Correct: {summary_stats['correct']} | "
                   f"✗ Wrong: {summary_stats['wrong']} | "
                   f"FP: {summary_stats['false_positive']} | "
                   f"Missed: {summary_stats['missed']}")
    
    return summary_stats


def _draw_dashed_rect(img, pt1, pt2, color, thickness=2, dash_length=10):
    """Draw a dashed rectangle."""
    x1, y1 = pt1
    x2, y2 = pt2
    
    # Draw 4 dashed lines
    _draw_dashed_line(img, (x1, y1), (x2, y1), color, thickness, dash_length)  # Top
    _draw_dashed_line(img, (x1, y2), (x2, y2), color, thickness, dash_length)  # Bottom
    _draw_dashed_line(img, (x1, y1), (x1, y2), color, thickness, dash_length)  # Left
    _draw_dashed_line(img, (x2, y1), (x2, y2), color, thickness, dash_length)  # Right


def _draw_dashed_line(img, pt1, pt2, color, thickness, dash_length):
    """Draw a dashed line."""
    x1, y1 = pt1
    x2, y2 = pt2
    
    dist = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
    num_dashes = int(dist / dash_length)
    
    for i in range(0, num_dashes, 2):
        start_ratio = i / num_dashes
        end_ratio = min((i + 1) / num_dashes, 1.0)
        
        start_x = int(x1 + (x2 - x1) * start_ratio)
        start_y = int(y1 + (y2 - y1) * start_ratio)
        end_x = int(x1 + (x2 - x1) * end_ratio)
        end_y = int(y1 + (y2 - y1) * end_ratio)
        
        cv2.line(img, (start_x, start_y), (end_x, end_y), color, thickness)


def _add_legend(img, colors):
    """Add legend to image."""
    h, w = img.shape[:2]
    
    legend_items = [
        ("Correct", colors['correct']),
        ("Wrong", colors['wrong']),
        ("False Positive", colors['false_positive']),
        ("Missed GT", colors['gt_missed']),
    ]
    
    # Legend position (top-left)
    x_start = 10
    y_start = 20
    box_size = 15
    padding = 5
    
    for i, (text, color) in enumerate(legend_items):
        y = y_start + i * (box_size + padding)
        cv2.rectangle(img, (x_start, y), (x_start + box_size, y + box_size), color, -1)
        cv2.putText(img, text, (x_start + box_size + 5, y + box_size - 3),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)


# =============================
# Helper function for multi-split evaluation
# =============================
def evaluate_all_splits(
    pipeline,
    data_root,
    conf=0.35,
    iou=0.5,
    save_dir=None,
    logger=None,
    img_size=224,
    class_names=None,
    splits=['test', 'valid', 'train'],
    yolo_num_classes=2,
    yolo_imgsz=800,
    use_center_match=False  # NEW: Use center-based matching
):
    """
    Evaluate pipeline on multiple splits and compare results.
    
    Args:
        pipeline: TwoStagePipeline or EnsemblePipeline
        data_root: Root directory containing train/valid/test folders
        conf: YOLO confidence threshold
        iou: IoU threshold
        save_dir: Directory to save results
        logger: Logger instance
        img_size: Crop size for classifier
        class_names: Dict mapping class idx to name
        splits: List of splits to evaluate
        yolo_num_classes: Number of YOLO classes (2 or 6)
    
    Returns:
        Dict with results for each split
    """
    all_results = {}
    
    for split in splits:
        # Get images for this split
        images_dir = Path(data_root) / split / "images"
        if not images_dir.exists():
            if logger:
                logger.warning(f"⚠️ Split '{split}' not found at {images_dir}")
            continue
        
        test_images = sorted(images_dir.glob("*.jpg"))
        if len(test_images) == 0:
            if logger:
                logger.warning(f"⚠️ No images found in {images_dir}")
            continue
        
        if logger:
            logger.info(f"\n{'='*60}")
            logger.info(f"📂 EVALUATING ON: {split.upper()} ({len(test_images)} images)")
            logger.info(f"{'='*60}")
        
        # Create split-specific save directory
        split_save_dir = Path(save_dir) / split if save_dir else None
        
        # Run evaluation
        results = evaluate_pipeline_with_coverage(
            pipeline=pipeline,
            test_images=test_images,
            conf=conf,
            iou=iou,
            save_dir=split_save_dir,
            logger=logger,
            img_size=img_size,
            gt_labels_root=data_root,
            class_names=class_names,
            split=split,
            yolo_num_classes=yolo_num_classes,
            yolo_imgsz=yolo_imgsz,
            use_center_match=use_center_match
        )
        
        all_results[split] = results
    
    # Print comparison summary
    if logger and len(all_results) > 1:
        logger.info("\n" + "="*70)
        logger.info("📊 CROSS-SPLIT COMPARISON")
        logger.info("="*70)
        logger.info(f"{'Split':<12} {'GT':>8} {'Det%':>10} {'Cls Acc%':>12} {'E2E%':>10}")
        logger.info("-"*70)
        for split, res in all_results.items():
            det_recall = res['detection_stage']['recall'] * 100
            cls_acc = res['classification_stage']['accuracy'] * 100
            e2e = res['end_to_end']['recall'] * 100
            total_gt = res['detection_stage']['total_gt']
            logger.info(f"{split:<12} {total_gt:>8} {det_recall:>9.1f}% {cls_acc:>11.1f}% {e2e:>9.1f}%")
        logger.info("="*70)
    
    return all_results


# =============================
# Usage example
# =============================
if __name__ == "__main__":
    print("""
    Usage:
    
    from evaluate_pipeline import (
        evaluate_pipeline_with_coverage,
        visualize_pipeline_predictions,
        evaluate_all_splits  # NEW: evaluate on multiple splits
    )
    
    classifier_data_root = '/path/to/augmented_set.v1i.yolov8'  # 6-class GT labels
    
    # ====================================
    # Option 1: YOLO 2-class + Classifier (default)
    # ====================================
    split = 'test'  
    test_images = sorted(Path(classifier_data_root).glob(f'{split}/images/*.jpg'))
    
    # YOLO 2-class mode (component/solder detection + classifier for 6-class)
    pipeline_results = evaluate_pipeline_with_coverage(
        pipeline=ensemble_pipeline,
        test_images=test_images,
        conf=0.25,
        iou=0.5,
        save_dir=f"{run_path}/pipeline_analysis/{split}",
        logger=logger,
        img_size=200,
        gt_labels_root=classifier_data_root,
        split=split,
        yolo_num_classes=2  # YOLO detects 2 classes, classifier does 6-class
    )
    
    # ====================================
    # Option 2: YOLO 6-class + Classifier (optional refinement)
    # ====================================
    # When using YOLO trained on 6 classes directly
    pipeline_results_6class = evaluate_pipeline_with_coverage(
        pipeline=ensemble_pipeline,
        test_images=test_images,
        conf=0.25,
        iou=0.5,
        save_dir=f"{run_path}/pipeline_analysis_6class/{split}",
        logger=logger,
        img_size=200,
        gt_labels_root=classifier_data_root,
        split=split,
        yolo_num_classes=6  # YOLO detects 6 classes, classifier refines
    )
    
    # ====================================
    # Option 3: Visualize predictions
    # ====================================
    visualize_pipeline_predictions(
        pipeline=ensemble_pipeline,
        test_images=test_images,
        gt_labels_root=classifier_data_root,
        save_dir=f"{run_path}/pipeline_analysis/{split}",
        conf=0.25,
        iou=0.5,
        img_size=200,
        max_images=50,
        logger=logger,
        split=split,
        yolo_num_classes=2  # Match with evaluation mode
    )
    
    # ====================================
    # Option 4: Evaluate ALL splits at once
    # ====================================
    all_results = evaluate_all_splits(
        pipeline=ensemble_pipeline,
        data_root=classifier_data_root,
        conf=0.25,
        iou=0.5,
        save_dir=f"{run_path}/pipeline_analysis",
        logger=logger,
        img_size=200,
        splits=['test', 'valid', 'train'],
        yolo_num_classes=2  # Can be 2 or 6
    )
    
    # Output will show comparison:
    # ======================================================================
    # 📊 CROSS-SPLIT COMPARISON
    # ======================================================================
    # Split             GT       Det%      Cls Acc%       E2E%
    # ----------------------------------------------------------------------
    # test             218       89.9%        81.1%       72.9%
    # valid            156       92.3%        84.5%       78.1%
    # train           1245       95.2%        88.3%       84.0%
    # ======================================================================
    """)