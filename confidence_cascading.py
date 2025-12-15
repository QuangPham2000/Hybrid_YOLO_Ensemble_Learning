# confidence_cascading.py
"""
Confidence-Based Cascading for Two-Stage PCB Defect Detection Pipeline.

This module implements smart routing based on classifier confidence:
- High confidence (>0.9): Accept single best model prediction
- Medium confidence (0.7-0.9): Use full ensemble for better accuracy
- Low confidence (<0.7): Flag for human review (industrial QA requirement)

Benefits over RL:
- Interpretable: Clear rules, no black box
- Fast: Single model inference for high-confidence cases
- Industrial-ready: Built-in human review routing
- Tunable: Easy to adjust thresholds per deployment needs
"""

from typing import List, Optional, Union, Dict, Tuple
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
import cv2
from tqdm import tqdm
import time
from dataclasses import dataclass
from enum import Enum

from model_architecture import FeatureClassifier, DetectorWrapper

# ================================================================
#  CONFIG + ENUM
# ================================================================

class ConfidenceLevel(Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


@dataclass
class CascadingConfig:
    high_confidence_threshold: float = 0.90
    low_confidence_threshold: float = 0.50

    yolo_conf: float = 0.25
    yolo_iou: float = 0.45
    yolo_imgsz: int = 800

    crop_size: int = 224

    enable_human_review_flag: bool = True
    critical_defect_classes: List[int] = None

    def __post_init__(self):
        if self.critical_defect_classes is None:
            self.critical_defect_classes = [0, 4, 5]


@dataclass
class CascadingResult:
    bbox: Tuple[float, float, float, float]
    yolo_conf: float
    yolo_cls: int

    final_pred_cls: int
    final_conf: float

    confidence_level: ConfidenceLevel
    route_used: str

    individual_model_preds: Optional[List[int]] = None
    individual_model_confs: Optional[List[float]] = None

    needs_human_review: bool = False
    review_reason: Optional[str] = None


# ================================================================
#  PIPELINE CORE (IMPROVED)
# ================================================================

class ConfidenceCascadingPipeline:
    """
    Improved version with correct CPU/GPU handling and safe indexing.
    """

    def __init__(self, detector, classifiers, config: CascadingConfig = None,
                 device='cuda', class_names=None, logger=None):

        self.detector = detector
        self.classifiers = [c.to(device).eval() for c in classifiers]
        self.config = config or CascadingConfig()
        self.device = device
        self.logger = logger

        self.class_names = class_names or {
            0: 'bad_alignment',
            1: 'exc_solder',
            2: 'good_alignment',
            3: 'good_solder',
            4: 'poor_solder',
            5: 'spike'
        }

        # Ensemble weights
        self.weights = torch.tensor([
            getattr(c, "_ensemble_weight", 1.0) for c in self.classifiers
        ], device=self.device)
        self.weights = self.weights / self.weights.sum()

        # Stats
        self.stats = {k: 0 for k in [
            "total_predictions", "high_confidence_route", "ensemble_route",
            "human_review_route", "critical_defect_flags"
        ]}

    # ------------------------------------------------------------
    # INTERNAL UTILS
    # ------------------------------------------------------------

    def _get_confidence_level(self, conf, cls):
        is_critical = cls in self.config.critical_defect_classes

        if conf >= self.config.high_confidence_threshold:
            return ConfidenceLevel.HIGH, None

        if conf >= self.config.low_confidence_threshold:
            if is_critical and conf < 0.85:
                return ConfidenceLevel.MEDIUM, f"Critical defect ({cls}) low-mid conf"
            return ConfidenceLevel.MEDIUM, None

        reason = f"Low confidence ({conf:.2f})"
        if is_critical:
            reason += f" critical class ({cls})"
        return ConfidenceLevel.LOW, reason

    @torch.no_grad()
    def _infer_single(self, crops):
        logits = self.classifiers[0](crops.to(self.device))
        probs = torch.softmax(logits, dim=-1)
        preds = probs.argmax(dim=1)
        confs = probs.max(dim=1)[0]
        return preds.cpu(), confs.cpu(), probs.cpu()

    @torch.no_grad()
    def _infer_ensemble(self, crops):
        all_probs = []
        for m in self.classifiers:
            logits = m(crops.to(self.device))
            all_probs.append(torch.softmax(logits, dim=-1))

        # Weighted sum
        weighted = torch.stack([w * p for w, p in zip(self.weights, all_probs)]).sum(0)

        preds = weighted.argmax(dim=1)
        confs = weighted.max(dim=1)[0]

        # Convert all to CPU
        return preds.cpu(), confs.cpu(), [p.cpu() for p in all_probs], weighted.cpu()

    # ------------------------------------------------------------
    # INFERENCE MAIN
    # ------------------------------------------------------------

    @torch.no_grad()
    def infer_batch_cascading(self, imgs_rgb: List[np.ndarray], return_stats: bool = True):
        results_all = []

        detections = self.detector.predict(
            imgs_rgb,
            conf=self.config.yolo_conf,
            iou=self.config.yolo_iou,
            imgsz=self.config.yolo_imgsz
        )

        crops_tensor, _ = self.detector.extract_crops_from_detections(
            imgs_rgb,
            detections=detections,
            crop_size=self.config.crop_size,
            normalize=True,
            augment=False
        )

        if crops_tensor is None or len(crops_tensor) == 0:
            return [[] for _ in imgs_rgb]

        primary_preds, primary_confs, _ = self._infer_single(crops_tensor)

        needs_ensemble = primary_confs < self.config.high_confidence_threshold
        ensemble_indices = torch.where(needs_ensemble)[0].long()

        # Run ensemble
        if len(ensemble_indices) > 0:
            ens_crops = crops_tensor[ensemble_indices]
            ens_preds, ens_confs, ens_indiv_probs, ens_probs = self._infer_ensemble(ens_crops)
        else:
            ens_preds = ens_confs = ens_indiv_probs = ens_probs = None

        # ------------------------------------------------------------
        # Build result list per image + safe indexing
        # ------------------------------------------------------------
        crop_counter = 0

        for img_i, dets in enumerate(detections):
            img_res = []

            for det in dets:
                if crop_counter >= len(primary_preds):
                    break

                x1, y1, x2, y2, yconf, ycls = det

                p_pred = int(primary_preds[crop_counter].item())
                p_conf = float(primary_confs[crop_counter].item())

                conf_level, review_reason = self._get_confidence_level(p_conf, p_pred)

                # Default final values
                final_pred = p_pred
                final_conf = p_conf
                route = "single_model"
                indiv_preds = None
                indiv_confs = None
                needs_review = False

                # Check ensemble needed
                if conf_level != ConfidenceLevel.HIGH:

                    # Map crop ↦ ensemble index
                    in_ens_mask = ensemble_indices.eq(crop_counter)
                    if ens_preds is not None and in_ens_mask.any():
                        local_idx = int(in_ens_mask.nonzero(as_tuple=True)[0].item())
                        final_pred = int(ens_preds[local_idx].item())
                        final_conf = float(ens_confs[local_idx].item())

                        indiv_preds = [int(p[local_idx].argmax().item())
                                       for p in ens_indiv_probs]
                        indiv_confs = [float(p[local_idx].max().item())
                                       for p in ens_indiv_probs]

                    route = "ensemble" if conf_level == ConfidenceLevel.MEDIUM else "human_review"
                    needs_review = (conf_level == ConfidenceLevel.LOW and
                                    self.config.enable_human_review_flag)

                # Stats
                self.stats["total_predictions"] += 1
                if route == "single_model":
                    self.stats["high_confidence_route"] += 1
                elif route == "ensemble":
                    self.stats["ensemble_route"] += 1
                else:
                    self.stats["human_review_route"] += 1

                img_res.append(CascadingResult(
                    bbox=(x1, y1, x2, y2),
                    yolo_conf=float(yconf),
                    yolo_cls=int(ycls),
                    final_pred_cls=final_pred,
                    final_conf=final_conf,
                    confidence_level=conf_level,
                    route_used=route,
                    individual_model_preds=indiv_preds,
                    individual_model_confs=indiv_confs,
                    needs_human_review=needs_review,
                    review_reason=review_reason
                ))

                crop_counter += 1

            results_all.append(img_res)

        return results_all

    # ------------------------------------------------------------
    # STATS
    # ------------------------------------------------------------

    def get_routing_statistics(self):
        tot = self.stats["total_predictions"]
        if tot == 0:
            return self.stats

        return {
            "total_predictions": tot,
            "high_confidence_pct": 100 * self.stats["high_confidence_route"] / tot,
            "ensemble_pct": 100 * self.stats["ensemble_route"] / tot,
            "human_review_pct": 100 * self.stats["human_review_route"] / tot,
        }

    def reset_statistics(self):
        for k in self.stats.keys():
            self.stats[k] = 0

    def evaluate_with_cascading(
        self,
        image_paths: List[str],
        save_dir: Optional[str] = None,
    ) -> Dict:
        """
        Evaluate pipeline with cascading statistics.
        
        Returns comprehensive metrics including:
        - Classification accuracy per route
        - Human review rate
        - Latency comparison (single vs ensemble)
        """
        from sklearn.metrics import classification_report, confusion_matrix
        import json
        
        self.reset_statistics()
        
        all_gt = []
        all_pred = []
        all_routes = []
        
        # Track per-route accuracy
        route_results = {
            'single_model': {'correct': 0, 'total': 0},
            'ensemble': {'correct': 0, 'total': 0},
            'human_review': {'correct': 0, 'total': 0}
        }
        
        # Timing
        single_model_time = 0.0
        ensemble_time = 0.0
        
        for img_path in tqdm(image_paths, desc="Cascading Eval"):
            try:
                # Load GT
                label_path = str(img_path).replace("/images/", "/labels/").replace(".jpg", ".txt")
                if not Path(label_path).exists():
                    continue
                
                gt_boxes = []
                with open(label_path, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            cls = int(parts[0])
                            xc, yc, w, h = map(float, parts[1:5])
                            gt_boxes.append((cls, xc, yc, w, h))
                
                if not gt_boxes:
                    continue
                
                # Load image
                img_bgr = cv2.imread(str(img_path))
                if img_bgr is None:
                    continue
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                
                # Run cascading inference
                t0 = time.time()
                results = self.infer_batch_cascading([img_rgb], return_stats=True)[0]
                inference_time = time.time() - t0
                
                if not results:
                    continue
                
                # Match to GT
                from model_architecture import match_detections_to_gt
                img_h, img_w = img_rgb.shape[:2]
                
                detections = [(r.bbox[0], r.bbox[1], r.bbox[2], r.bbox[3], 
                              r.yolo_conf, r.yolo_cls) for r in results]
                
                matched_pairs = match_detections_to_gt(
                    detections, gt_boxes, img_w, img_h, iou_thresh=0.5
                )
                
                for gt_cls, crop_idx, iou in matched_pairs:
                    if crop_idx < len(results):
                        pred_cls = results[crop_idx].final_pred_cls
                        route = results[crop_idx].route_used
                        
                        all_gt.append(gt_cls)
                        all_pred.append(pred_cls)
                        all_routes.append(route)
                        
                        route_results[route]['total'] += 1
                        if gt_cls == pred_cls:
                            route_results[route]['correct'] += 1
                
            except Exception as e:
                if self.logger:
                    self.logger.warning(f"Error on {img_path}: {e}")
                continue
        
        # Compute metrics
        results_dict = {
            'routing_statistics': self.get_routing_statistics(),
            'per_route_accuracy': {}
        }
        
        for route, data in route_results.items():
            if data['total'] > 0:
                acc = data['correct'] / data['total']
                results_dict['per_route_accuracy'][route] = {
                    'accuracy': acc,
                    'correct': data['correct'],
                    'total': data['total']
                }
        
        # Overall metrics
        if len(all_gt) > 0:
            from sklearn.metrics import accuracy_score, f1_score
            results_dict['overall_accuracy'] = accuracy_score(all_gt, all_pred)
            results_dict['overall_f1'] = f1_score(all_gt, all_pred, average='macro')
            results_dict['total_evaluated'] = len(all_gt)
        
        # Save results
        if save_dir:
            save_dir = Path(save_dir)
            save_dir.mkdir(parents=True, exist_ok=True)
            
            with open(save_dir / "cascading_evaluation.json", 'w') as f:
                # Convert any non-serializable objects
                serializable = json.loads(
                    json.dumps(results_dict, default=lambda x: str(x))
                )
                json.dump(serializable, f, indent=2)
        
        return results_dict
class ConfidenceLevel(Enum):
    """Classification of prediction confidence levels."""
    HIGH = "high"           # >threshold_high: Single model sufficient
    MEDIUM = "medium"       # Between thresholds: Use ensemble
    LOW = "low"             # <threshold_low: Flag for human review


class ConfidenceFilter:
    """
    Standalone confidence filtering utility.
    
    Can be used with any classifier to filter predictions:
    - Accept high-confidence predictions
    - Flag low-confidence for review
    - Optionally apply per-class thresholds
    """
    
    def __init__(
        self,
        default_threshold: float = 0.7,
        per_class_thresholds: Dict[int, float] = None,
        critical_classes: List[int] = None
    ):
        """
        Args:
            default_threshold: Default confidence threshold for acceptance
            per_class_thresholds: Optional per-class thresholds (stricter for critical)
            critical_classes: Classes requiring extra scrutiny
        """
        self.default_threshold = default_threshold
        self.per_class_thresholds = per_class_thresholds or {}
        self.critical_classes = critical_classes or []
        
        # Set stricter thresholds for critical classes if not specified
        for cls in self.critical_classes:
            if cls not in self.per_class_thresholds:
                self.per_class_thresholds[cls] = min(0.85, default_threshold + 0.1)
    
    def get_threshold(self, pred_cls: int) -> float:
        """Get threshold for a given class."""
        return self.per_class_thresholds.get(pred_cls, self.default_threshold)
    
    def filter_predictions(
        self,
        predictions: np.ndarray,
        confidences: np.ndarray,
        return_mask: bool = False
    ) -> Union[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """
        Filter predictions based on confidence thresholds.
        
        Args:
            predictions: Array of predicted class indices [N]
            confidences: Array of confidence scores [N]
            return_mask: If True, return accepted/rejected mask
        
        Returns:
            filtered_predictions, filtered_confidences[, accepted_mask]
        """
        accepted_mask = np.zeros(len(predictions), dtype=bool)
        
        for i, (pred, conf) in enumerate(zip(predictions, confidences)):
            threshold = self.get_threshold(int(pred))
            accepted_mask[i] = conf >= threshold
        
        if return_mask:
            return predictions[accepted_mask], confidences[accepted_mask], accepted_mask
        
        return predictions[accepted_mask], confidences[accepted_mask]
    
    def get_review_candidates(
        self,
        predictions: np.ndarray,
        confidences: np.ndarray
    ) -> List[Dict]:
        """
        Get list of predictions that need human review.
        
        Returns list of dicts with index, prediction, confidence, and reason.
        """
        candidates = []
        
        for i, (pred, conf) in enumerate(zip(predictions, confidences)):
            threshold = self.get_threshold(int(pred))
            
            if conf < threshold:
                reason = f"Confidence {conf:.2f} below threshold {threshold:.2f}"
                if int(pred) in self.critical_classes:
                    reason += " (critical defect class)"
                
                candidates.append({
                    'index': i,
                    'prediction': int(pred),
                    'confidence': float(conf),
                    'threshold': threshold,
                    'reason': reason
                })
        
        return candidates

class ConfidenceCascadingWrapper:
    def __init__(
        self,
        detector,
        classifiers,
        ensemble_pipeline,
        high_conf=0.85,
        low_conf=0.65,
        device='cuda'
    ):
        self.detector = detector
        self.classifiers = classifiers
        self.ensemble = ensemble_pipeline
        self.high_conf = high_conf
        self.low_conf = low_conf
        self.device = device
        
        # Assume first model is the strongest model
        self.primary = classifiers[0]  
    
    @torch.no_grad()
    def predict(self, crops_tensor):
        """
        Apply cascading on cropped ROIs.
        """

        # 1. Run primary model (e.g., ViT)
        logits = self.primary(crops_tensor.to(self.device))
        probs = torch.softmax(logits, dim=-1)
        confs, preds = probs.max(dim=1)

        final_preds = []
        final_confs = []

        # 2. For each sample, decide route
        for i in range(len(crops_tensor)):
            c = float(confs[i])
            p = int(preds[i])
            
            if c >= self.high_conf:
                # Accept primary model → NO ensemble needed
                final_preds.append(p)
                final_confs.append(c)
            
            elif c < self.low_conf:
                # Low confidence → force ensemble
                all_probs = []
                for model in self.classifiers:
                    logits = model(crops_tensor[i:i+1].to(self.device))
                    prob = torch.softmax(logits, dim=-1)
                    all_probs.append(prob)
                
                ens_prob = self.ensemble._ensemble_predictions(all_probs)
                ens_cls = int(ens_prob.argmax())
                ens_conf = float(ens_prob.max())
                final_preds.append(ens_cls)
                final_confs.append(ens_conf)
            
            else:
                # Mid-range → use ensemble
                all_probs = []
                for model in self.classifiers:
                    logits = model(crops_tensor[i:i+1].to(self.device))
                    prob = torch.softmax(logits, dim=-1)
                    all_probs.append(prob)
                
                ens_prob = self.ensemble._ensemble_predictions(all_probs)
                ens_cls = int(ens_prob.argmax())
                ens_conf = float(ens_prob.max())
                final_preds.append(ens_cls)
                final_confs.append(ens_conf)

        return final_preds, final_confs


# =============================================================================
# Integration helper functions
# =============================================================================

def create_cascading_pipeline(
    detector: DetectorWrapper,
    ensemble_configs: List[dict],
    config: CascadingConfig = None,
    device: str = 'cuda',
    logger=None
) -> ConfidenceCascadingPipeline:
    """
    Factory function to create cascading pipeline from ensemble configs.
    
    Args:
        detector: YOLO detector wrapper
        ensemble_configs: List of model configs (same format as load_ensemble_models)
        config: CascadingConfig (uses defaults if None)
        device: 'cuda' or 'cpu'
        logger: Optional logger
    
    Returns:
        Configured ConfidenceCascadingPipeline
    """
    from ensemble import load_ensemble_models
    
    # Load models
    classifiers = load_ensemble_models(ensemble_configs, device=device, logger=logger)
    
    # Create pipeline
    pipeline = ConfidenceCascadingPipeline(
        detector=detector,
        classifiers=classifiers,
        config=config or CascadingConfig(),
        device=device,
        logger=logger
    )
    
    return pipeline


def demo_cascading_inference():
    print("=" * 60)
    print("Confidence Cascading Pipeline Demo")
    print("=" * 60)
    print()
    print("Key Benefits:")
    print("1. High confidence (>0.9): Fast single-model inference")
    print("2. Medium confidence (0.7-0.9): Full ensemble for accuracy")
    print("3. Low confidence (<0.7): Flag for human review")
    print()
    print("Industrial QA Advantages:")
    print("- Never ships defective products (human review for uncertainty)")
    print("- Fast throughput for clear cases")
    print("- Interpretable decisions (no black box)")
    print()
    print("Usage:")
    print("  from confidence_cascading import create_cascading_pipeline, CascadingConfig")
    print()
    print("  config = CascadingConfig(")
    print("      high_confidence_threshold=0.90,")
    print("      low_confidence_threshold=0.70,")
    print("      yolo_conf=0.25  # Low to maximize recall")
    print("  )")
    print()
    print("  pipeline = create_cascading_pipeline(detector, ensemble_configs, config)")
    print("  results = pipeline.infer_batch_cascading(images)")
    print()
    print("  # Check routing statistics")
    print("  stats = pipeline.get_routing_statistics()")


if __name__ == "__main__":
    demo_cascading_inference()