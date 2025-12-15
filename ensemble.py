# ensemble.py
"""
Ensemble learning implementation for multi-model classification.

Provides:
- EnsemblePipeline: Two-stage pipeline with multiple classifiers
- load_ensemble_models: Helper to load multiple trained models
- Weighted voting, soft voting, and hard voting strategies
"""

from typing import List, Optional, Union
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
import cv2
from tqdm import tqdm
import matplotlib.pyplot as plt
import torchvision.transforms as transforms
import time
from model_architecture import FeatureClassifier, DetectorWrapper

timestamp = time.strftime("%Y_%m_%d")
run_path = f"/mnt/WorkDrive/thesis_project/HyReT-YOLO/training_runs/Two_Stage_Training/{timestamp}"
def load_ensemble_models(
    model_configs: List[dict],
    device: str = 'cuda',
    logger=None
) -> List[FeatureClassifier]:
    """
    Load multiple trained classifier models for ensemble.
    
    Args:
        model_configs: List of dicts with keys:
            - 'model_name': timm model name (e.g., 'deit_base_patch16_224')
            - 'checkpoint_path': path to trained weights
            - 'weight': optional weight for weighted voting (default 1.0)
        device: 'cuda' or 'cpu'
        logger: optional logger for info messages
    
    Returns:
        List of loaded FeatureClassifier models in eval mode
    
    Example:
        model_configs = [
            {
                'model_name': 'deit_base_patch16_224',
                'checkpoint_path': '/path/to/deit_model_final.pth',
                'weight': 1.0
            },
            {
                'model_name': 'tf_efficientnetv2_b3',
                'checkpoint_path': '/path/to/efficientnet_model_final.pth',
                'weight': 0.9
            }
        ]
        models = load_ensemble_models(model_configs, device='cuda')
    """
    models = []
    weights = []
    
    for config in model_configs:
        model_name = config['model_name']
        checkpoint_path = config['checkpoint_path']
        weight = config.get('weight', 1.0)
        
        if not Path(checkpoint_path).exists():
            if logger:
                logger.warning(f"⚠️ Checkpoint not found: {checkpoint_path}, skipping {model_name}")
            continue
        
        # Load model
        model = FeatureClassifier(
            model_name=model_name,
            num_classes=6,
            pretrained=False  # Don't load ImageNet weights, we're loading trained weights
        )
        
        # Load checkpoint
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        
        if "model_state_dict" in ckpt:
            model.load_state_dict(ckpt["model_state_dict"])
        elif "model" in ckpt:
            model.load_state_dict(ckpt["model"])
        else:
            model.load_state_dict(ckpt)
        
        model.to(device).eval()
        models.append(model)
        weights.append(weight)
        
        if logger:
            logger.info(f"✅ Loaded {model_name} (weight={weight:.2f})")
    
    if len(models) == 0:
        raise RuntimeError("No models loaded! Check checkpoint paths.")
    
    # Store weights as attribute for later use
    for model, w in zip(models, weights):
        model._ensemble_weight = w
    
    return models


class EnsemblePipeline:
    """
    Two-stage detection + classification pipeline with ensemble of classifiers.
    
    Supports three ensemble methods:
    - 'hard': Hard voting (majority vote on predicted classes)
    - 'soft': Soft voting (average probability distributions)
    - 'weighted': Weighted soft voting (weight models by validation accuracy)
    """
    
    def __init__(
        self,
        detector: DetectorWrapper,
        classifiers: List[FeatureClassifier],
        device: str = 'cuda',
        ensemble_method: str = 'weighted'
    ):
        """
        Args:
            detector: DetectorWrapper for YOLO
            classifiers: List of FeatureClassifier models
            device: 'cuda' or 'cpu'
            ensemble_method: 'hard', 'soft', or 'weighted'
        """
        self.detector = detector
        self.classifiers = [c.to(device).eval() for c in classifiers]
        self.device = device
        self.ensemble_method = ensemble_method
        
        # Extract weights if available (set during loading)
        self.weights = torch.tensor([
            getattr(c, '_ensemble_weight', 1.0) for c in self.classifiers
        ]).to(device)
        
        # Normalize weights
        self.weights = self.weights / self.weights.sum()
        
        print(f"🎯 Ensemble initialized with {len(self.classifiers)} models")
        print(f"   Method: {ensemble_method}")
        print(f"   Weights: {self.weights.cpu().numpy()}")
    
    @torch.no_grad()
    def infer_batch(
        self,
        imgs_rgb: List[np.ndarray],
        yolo_conf: float = 0.25,
        iou: float = 0.45,
        crop_size: int = 224,
        visualize: bool = False,
        use_tta: bool = False,
        yolo_imgsz: int = 640,
        save_dir: Optional[Union[str, Path]] = None,
        logger=None,
    ):
        """
        Run inference with ensemble of classifiers.
        
        Args:
            imgs_rgb: List of RGB numpy arrays
            yolo_conf: YOLO confidence threshold
            iou: YOLO IoU threshold
            crop_size: Crop size for classifiers
            visualize: Show visualization
            use_tta: Use test-time augmentation
        
        Returns:
            List of detection results per image
        """
        results_all = []
        
        if self.detector is None:
            raise RuntimeError("Detector not initialized.")
        
        # Step 1: YOLO detection
        detections = self.detector.predict(imgs_rgb, conf=yolo_conf, iou=iou, imgsz=yolo_imgsz, visualize=True, save_dir=f"{run_path}/ensemble_yolo_inference")
        
        # Step 2: Extract crops
        crops_tensor, _ = self.detector.extract_crops_from_detections(
            imgs_rgb,
            detections=detections,
            crop_size=crop_size,
            normalize=True,
            augment=False
        )
        
        if crops_tensor is None or len(crops_tensor) == 0:
            print("⚠️ No crops found – skipping classifier inference.")
            return results_all
        
        # Step 3: Get predictions from all models
        all_probs = []
        
        for model in self.classifiers:
            model.eval()
            
            if use_tta:
                # Test-time augmentation
                tta_transforms = [
                    transforms.Lambda(lambda x: x),  # Original
                    # transforms.RandomHorizontalFlip(p=1.0),
                    # transforms.RandomVerticalFlip(p=1.0),
                ]
                
                tta_probs = []
                for tfm in tta_transforms:
                    aug_crops = torch.stack([tfm(c) for c in crops_tensor])
                    logits = model(aug_crops.to(self.device))
                    probs = torch.softmax(logits, dim=-1)
                    tta_probs.append(probs)
                
                # Average TTA predictions
                model_probs = torch.stack(tta_probs).mean(dim=0)
            else:
                # Standard inference
                logits = model(crops_tensor.to(self.device))
                model_probs = torch.softmax(logits, dim=-1)
            
            all_probs.append(model_probs)
        
        # Step 4: Ensemble predictions
        final_probs = self._ensemble_predictions(all_probs)
        final_probs = final_probs.cpu().numpy()
        
        # Step 5: Map results back per image
        idx = 0
        for img_i, dets in enumerate(detections):
            img_results = []
            for d in dets:
                if idx >= len(final_probs):
                    break
                
                x1, y1, x2, y2, yconf, ycls = d
                p = final_probs[idx]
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
            
            # Optional visualization
            if visualize and len(img_results) > 0:
                vis = imgs_rgb[img_i].copy()
                for r in img_results:
                    x1, y1, x2, y2 = map(int, r["bbox"])
                    label = f"Ensemble:{r['classifier_pred_cls']} ({r['classifier_conf']:.2f})"
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(vis, label, (x1, y1-6),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
                
                plt.figure(figsize=(10, 8))
                plt.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
                plt.axis("off")
                plt.title(f"Image {img_i} - Ensemble Predictions")
                plt.tight_layout()
                plt.show()
        
        return results_all
    
    def _ensemble_predictions(self, all_probs: List[torch.Tensor]) -> torch.Tensor:
        """
        Combine predictions from multiple models.
        
        Args:
            all_probs: List of probability tensors [N, num_classes] from each model
        
        Returns:
            Combined probability tensor [N, num_classes]
        """
        if self.ensemble_method == 'hard':
            # Hard voting: majority vote on predicted classes
            preds = torch.stack([p.argmax(dim=1) for p in all_probs], dim=1)  # [N, num_models]
            final_preds = torch.mode(preds, dim=1)[0]  # [N]
            
            # Convert to one-hot probabilities
            num_classes = all_probs[0].size(1)
            final_probs = torch.zeros(len(final_preds), num_classes).to(self.device)
            final_probs.scatter_(1, final_preds.unsqueeze(1), 1.0)
            
        elif self.ensemble_method == 'soft':
            # Soft voting: simple average of probabilities
            final_probs = torch.stack(all_probs).mean(dim=0)
            
        elif self.ensemble_method == 'weighted':
            # Weighted soft voting: weighted average of probabilities
            weighted_probs = []
            for i, probs in enumerate(all_probs):
                weighted_probs.append(self.weights[i] * probs)
            final_probs = torch.stack(weighted_probs).sum(dim=0)
            
        else:
            raise ValueError(f"Unknown ensemble method: {self.ensemble_method}")
        
        return final_probs
    
    def evaluate_pipeline(
        self,
        image_paths: List[str],
        iou_thresh: float = 0.5,
        conf: float = 0.25,
        save_dir: Optional[str] = None,
        logger=None,
        img_size: int = 224,
        yolo_imgsz: int = 416,
    ):
        """
        Evaluate ensemble pipeline on test images.
        
        Args:
            image_paths: List of test image paths
            iou_thresh: IoU threshold for matching
            conf: YOLO confidence threshold
            save_dir: Directory to save results
            logger: Logger for info messages
            img_size: Crop size
        
        Returns:
            Dictionary with evaluation metrics
        """
        from sklearn.metrics import classification_report, confusion_matrix
        import seaborn as sns
        import json
        
        if logger:
            logger.info("[ENSEMBLE EVAL] Starting pipeline evaluation...")
        
        t0 = time.time()
        all_gt, all_pred = [], []
        correct_pipeline, total_pipeline = 0, 0
        
        # YOLO evaluation
        if logger:
            logger.info("[YOLO] Running detection evaluation...")
        
        yolo_metrics = self.detector.model.val(
            data=self.detector.model.overrides.get("data", None),
            conf=conf,
            iou=iou_thresh,
            device=self.device,
            plots=False,
            verbose=False
        )
        
        map50 = float(yolo_metrics.box.map50)
        map75 = float(yolo_metrics.box.map75)
        recall = float(yolo_metrics.box.r.mean())
        precision = float(yolo_metrics.box.p.mean())
        
        yolo_results = {
            "mAP50": map50,
            "mAP75": map75,
            "precision": precision,
            "recall": recall
        }
        
        if logger:
            logger.info(f"[YOLO] mAP50={map50:.3f}, Precision={precision:.3f}, Recall={recall:.3f}")
        
        # Ensemble classifier evaluation
        if logger:
            logger.info("[ENSEMBLE] Running classification on crops...")
        
        for model in self.classifiers:
            model.eval()
        
        for img_path in tqdm(image_paths, desc="Ensemble Eval", ncols=90):
            try:
                # Load GT labels
                label_path = str(img_path).replace("/images/", "/labels/").replace(".jpg", ".txt")
                if not Path(label_path).exists():
                    continue
                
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
                
                # Run detection
                img_bgr = cv2.imread(str(img_path))
                if img_bgr is None:
                    continue
                
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                detections = self.detector.predict([img_rgb], conf=conf, iou=iou_thresh, imgsz=yolo_imgsz)[0]
                
                if detections is None or len(detections) == 0:
                    continue
                
                # Extract crops
                crops_tensor, _ = self.detector.extract_crops_from_detections(
                    imgs_bgr=[img_rgb],
                    detections=[detections],
                    crop_size=img_size,
                    normalize=True
                )
                
                if crops_tensor is None or len(crops_tensor) == 0:
                    continue
                
                # Ensemble inference
                all_probs = []
                for model in self.classifiers:
                    logits = model(crops_tensor.to(self.device))
                    probs = torch.softmax(logits, dim=-1)
                    all_probs.append(probs)
                
                final_probs = self._ensemble_predictions(all_probs)
                preds = final_probs.argmax(dim=1).cpu().numpy()
                
                # Match predictions to GT
                from model_architecture import match_detections_to_gt
                img_h, img_w = img_rgb.shape[:2]
                matched_pairs = match_detections_to_gt(detections, gt_boxes, img_w, img_h, iou_thresh=0.5)
                
                for gt_cls, crop_idx, iou in matched_pairs:
                    if crop_idx < len(preds):
                        all_gt.append(gt_cls)
                        all_pred.append(preds[crop_idx])
                        if gt_cls == preds[crop_idx]:
                            correct_pipeline += 1
                        total_pipeline += 1
                
            except Exception as e:
                if logger:
                    logger.warning(f"[WARN] Error on {img_path}: {e}")
                continue
        
        # Classification metrics
        if len(all_gt) > 0:
            report = classification_report(all_gt, all_pred, output_dict=True, zero_division=0)
            confmat = confusion_matrix(all_gt, all_pred)
            
            classifier_results = {
                "accuracy": report["accuracy"],
                "macro_precision": report["macro avg"]["precision"],
                "macro_recall": report["macro avg"]["recall"],
                "macro_f1": report["macro avg"]["f1-score"]
            }
            
            if logger:
                logger.info(f"[ENSEMBLE] Acc={classifier_results['accuracy']*100:.2f}% | "
                          f"Precision={classifier_results['macro_precision']*100:.2f}% | "
                          f"Recall={classifier_results['macro_recall']*100:.2f}% | "
                          f"F1={classifier_results['macro_f1']*100:.2f}%")
            
            # Save confusion matrix
            if save_dir:
                save_dir = Path(save_dir)
                save_dir.mkdir(parents=True, exist_ok=True)
                
                plt.figure(figsize=(8, 6))
                sns.heatmap(confmat, annot=True, fmt="d", cmap="Blues")
                plt.title("Ensemble Confusion Matrix")
                plt.xlabel("Predicted")
                plt.ylabel("True")
                plt.tight_layout()
                plt.savefig(save_dir / "ensemble_confusion_matrix.png")
                plt.close()
        else:
            classifier_results = None
            if logger:
                logger.warning("[ENSEMBLE] No valid predictions")
        
        # Combined metrics
        combined_acc = (correct_pipeline / total_pipeline) if total_pipeline > 0 else 0.0
        total_time = time.time() - t0
        fps = len(image_paths) / total_time if total_time > 0 else 0.0
        
        metrics_summary = {
            "YOLO": yolo_results,
            "Ensemble_Classifier": classifier_results,
            "Combined_Accuracy": combined_acc,
            "FPS": fps,
            "Latency_ms": 1000.0 / fps if fps > 0 else None
        }
        
        # Save to JSON
        if save_dir:
            with open(Path(save_dir) / "ensemble_eval_summary.json", "w") as f:
                json.dump(metrics_summary, f, indent=4)
        
        if logger:
            logger.info(f"[ENSEMBLE] Combined Acc={combined_acc*100:.2f}% | FPS={fps:.2f}")
            logger.info("✅ Ensemble evaluation completed.")
        
        return metrics_summary

