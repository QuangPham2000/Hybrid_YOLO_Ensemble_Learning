# train_pipeline.py
"""
Training orchestration script.
Features:
- Train classifier from CropsDataset or SolderDatasetClassify
- Generate offline crops using DetectorWrapper
- Simple online RL-driven loop skeleton (REINFORCE)
"""

import time
import os
from pathlib import Path
import torch
from torch.utils.data import DataLoader
import logging
from dataset import SolderDatasetClassify, CropsDataset, oversample_yolo_dataset
from model_architecture import FeatureClassifier, DetectorWrapper, TwoStagePipeline, extract_crops_from_gt_labels, extract_mixed_crops_for_training, oversample_minority_classes, train_classifier, evaluate_detection_coverage, extract_clean_crops_for_classifier
from ensemble import load_ensemble_models, EnsemblePipeline
import numpy as np
import cv2
from glob import glob
import json
from rl_controller import rl_online_demo
import yaml
from evaluate_pipeline import evaluate_pipeline_with_coverage, visualize_pipeline_predictions, evaluate_all_splits, evaluate_pipeline_with_cascading
from confidence_cascading import ConfidenceCascadingPipeline, CascadingConfig
from xgboost_ensemble import train_xgboost_ensemble, compare_ensemble_methods
######################################################################################
def load_classifier(model_name, checkpoint_path, device='cuda'):
    model = FeatureClassifier(model_name=model_name, num_classes=6, pretrained=False)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model.load_state_dict(ckpt)
    model.to(device).eval()
    return model
##################################################################################
work_dir = '/mnt/WorkDrive/thesis_project/HyReT-YOLO'
dataset_dir = '/mnt/D_Drive/Study/MECHATRONICS_MASTER_DEGREE/Master_Thesis/Datasets/main_use'
timestamp = time.strftime("%Y_%m_%d")
run_path = f"{work_dir}/training_runs/Two_Stage_Training/{timestamp}"
os.makedirs(run_path, exist_ok=True)
os.makedirs(f"{run_path}/logs", exist_ok=True)

# === Setup Logger ===
def setup_logger(name="train_pipeline", log_file=f"{run_path}/logs/train.log"):
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    # Console handler
    c_handler = logging.StreamHandler()
    c_handler.setLevel(logging.INFO)
    c_format = logging.Formatter("[%(asctime)s] %(message)s", "%H:%M:%S")
    c_handler.setFormatter(c_format)

    # File handler
    f_handler = logging.FileHandler(log_file, mode="w")
    f_handler.setLevel(logging.INFO)
    f_format = logging.Formatter("[%(asctime)s] %(levelname)s: %(message)s", "%Y-%m-%d %H:%M:%S")
    f_handler.setFormatter(f_format)

    logger.addHandler(c_handler)
    logger.addHandler(f_handler)
    return logger

logger = setup_logger()

# === Main Training Pipeline === #
def main():
    # === CONFIG === #
    conf = 0.35
    iou = 0.50

    # === Ensemble Model Configs === #
    convnext_small_path= f'{work_dir}/training_runs/Two_Stage_Training/convnext_small_GT_noAug_noOversamp/model_final.pth'
    deit_path= f'{work_dir}/training_runs/Two_Stage_Training/deit_base_patch16_224_GT_noAug_noOversamp/model_final.pth'
    convnextv2_path = f'{work_dir}/training_runs/Two_Stage_Training/2025_11_29/convnextv2_tiny_training_checkpoints/model_final.pth'
    efficientnet_path = f'{work_dir}/training_runs/Two_Stage_Training/2025_11_29/tf_efficientnetv2_m_training_checkpoints/model_final.pth'
    mobilenet_path = f'{work_dir}/training_runs/Two_Stage_Training/2025_11_29/mobilenetv4_conv_large_training_checkpoints/model_final.pth'
    #mobilenet_path = f'{work_dir}/training_runs/Two_Stage_Training/mobilenetv4_conv_large_GT_noAug_noOversamp/model_final.pth'
    # Define your trained models
    ensemble_configs = [
        {
            'model_name': 'convnextv2_tiny',
            'checkpoint_path': convnextv2_path,
            'weight': 1.00
        },
        {
           'model_name': 'tf_efficientnetv2_m',
           'checkpoint_path': efficientnet_path,
           'weight': 0.90
        },
        {
            'model_name': 'mobilenetv4_conv_large',
            'checkpoint_path': mobilenet_path,
            'weight': 0.70
        },
        {
            'model_name': 'deit_base_patch16_224',
            'checkpoint_path': deit_path,
            'weight': 0.80
        },
        # {
        #     'model_name': 'convnext_small',
        #     'checkpoint_path': convnext_small_path,
        #     'weight': 0.70
        # }
    ]

    ## YOLO Training Configs
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    CLASSIFIER_CLASS_NAMES = {
        0: 'bad_alignment',
        1: 'exc_solder',
        2: 'good_alignment',
        3: 'good_solder',
        4: 'poor_solder',
        5: 'spike'
    }
    yolo_pretrained_version='yolov8m.pt'
    yolo_target_per_class = 564  # For yolo oversampling
    yolo_class_model = 2  # 2-class or 6-class YOLO detector
    yolo_epochs = 100
    yolo_batch_size = 4
    yolo_lr = 0.005
    yolo_img_size = 800
    yolo_patience = 25

    if yolo_class_model == 2:
        yolo_yaml = f'{dataset_dir}/augmented_set.v1i.yolov8_2class/data_absolute.yaml'
        yolo_data_root = f'{dataset_dir}/augmented_set.v1i.yolov8_2class'
        yolo_best_model_path = f'{run_path}/yolo_train_2class/weights/best.pt'
    elif yolo_class_model == 6:
        yolo_yaml = f'{dataset_dir}/augmented_set.v1i.yolov8/data.yaml'
        yolo_data_root = f'{dataset_dir}/augmented_set.v1i.yolov8'
        yolo_best_model_path = f'{run_path}/yolo_train_6class/weights/best.pt'
    yolo_finetune_model_path = f'{run_path}/yolo_finetune/weights/best.pt'
    yolo_iou = 0.7
    enable_yolo_oversampling = False
    ## Fine-tuning Yolo Configs
    enable_yolo_finetuning = False

    ## Classifier Training Configs
    classifier_target_per_class = 564  # For oversampling
    classifier_data_root = f'{dataset_dir}/augmented_set.v1i.yolov8'
    classifier_epochs = 100
    classifier_model_name = 'tf_efficientnetv2_m' #  Options: 'vit_base_patch16_224', 'deit_base_patch16_224', 'mobilenetv4_conv_large', 'tf_efficientnetv2_b3'
    classifier_batch_size = 32
    classifier_lr = 1e-4
    classifier_img_size = 224
    classifier_save_dir = f'{run_path}/{classifier_model_name}_training_checkpoints'
    classifier_model_path = f'{classifier_save_dir}/model_final.pth'
    gt_crops_dir = f'{run_path}/{classifier_model_name}_GT_crops'
    enable_classifier_training = False
    ## Fine-tuning Classifier Configs
    enable_yolo_crop_finetuning = False

    ## RL Configs
    enable_RL = False

    ## Ensemble Learning Configs
    enable_ensemble_learning = True
    ensemble_method = 'weighted'  # Options: 'hard', 'soft', 'weighted'
    enable_single_model_comparison = False
    enable_visualize_pipeline_predictions=False
    enable_single_model_pipeline_evaluation = False

    ## Cascading
    enable_cascading_conf = False
    high_conf = 0.9
    low_conf = 0.3

    ## XGboost
    enable_xgboost_training = False


    # Load data.yaml
    with open(yolo_yaml, 'r') as f:
        data = yaml.safe_load(f)

    # Print mapping
    print("Class ID Mapping:")
    for idx, name in enumerate(data['names']):
        print(f"  Class {idx}: {name}")

    # === TRAINING PIPELINE ===
    logger.info("🎯 Starting main training pipeline...")
    # === YOLO Detector ===
    logger.info(f"=== Training mode: YOLO using {yolo_pretrained_version} ===")
    if os.path.exists(yolo_finetune_model_path) and enable_yolo_finetuning:
        logger.info("🔁 Found trained YOLO fine-tuned model, skipping training...")
        # === Load trained YOLO fine-tuned model ===
        detector = DetectorWrapper(model_path=yolo_finetune_model_path, device=device)
        summary = detector.evaluate_performance(data_yaml=yolo_yaml, imgsz=yolo_img_size, conf=conf)
        print(summary)
        logger.info(f"✅ YOLO fine-tuned model ready on {device}") 

        print("\n🔍 Analyzing YOLO Detection Coverage...")
        # Get test images
        test_images = sorted(Path(yolo_data_root).glob('test/images/*.jpg'))

        # Analyze detection coverage
        # coverage_results = evaluate_detection_coverage(
        #     detector=detector,
        #     image_paths=test_images,
        #     conf=0.35,  # Test với confidence khác nhau
        #     save_dir=f"{run_path}/coverage_analysis",
        #     logger=logger
        # )

    elif os.path.exists(yolo_best_model_path) and not os.path.exists(yolo_finetune_model_path) and enable_yolo_finetuning:
        detector = DetectorWrapper(model_path=yolo_best_model_path, device=device)
        summary = detector.evaluate_performance(data_yaml=yolo_yaml, imgsz=yolo_img_size)
        print(summary)
        logger.info("✅ YOLO best model loaded and evaluated.")
        detector_finetune = DetectorWrapper(model_path=yolo_best_model_path, device=device)
        logger.info("Starting YOLO fine-tune training...")
        detector_finetune.train(
                    data_yaml=yolo_yaml,
                    epochs=50,
                    imgsz=yolo_img_size,
                    batch=yolo_batch_size,
                    lr0=0.001,
                    project=run_path,
                    name='yolo_finetune'
        )
        logger.info("✅ YOLO fine-tune training completed.")
        summary_finetune = detector_finetune.evaluate_performance(data_yaml=yolo_yaml, imgsz=yolo_img_size)
        print(summary_finetune)
        logger.info(f"✅ YOLO fine-tuned model ready on {device}")

        print("\n🔍 Analyzing YOLO Detection Coverage...")
        # Get test images
        test_images = sorted(Path(yolo_data_root).glob('test/images/*.jpg'))

        # Analyze detection coverage
        # coverage_results = evaluate_detection_coverage(
        #     detector=detector,
        #     image_paths=test_images,
        #     conf=0.35,  # Test với confidence khác nhau
        #     save_dir=f"{run_path}/coverage_analysis",
        #     logger=logger
        # )

    elif os.path.exists(yolo_best_model_path) and not enable_yolo_finetuning:
        logger.info("🔁 Found trained YOLO best model, skipping training...")
        # === Load trained YOLO best model ===
        detector = DetectorWrapper(model_path=yolo_best_model_path, device=device)

        # 2️⃣ Inference test with visualization
        #logger.info("Starting YOLO inference test...")
        #val_images = glob(f"{yolo_data_root}/valid/images/*.jpg")
        #train_images = glob(f"{yolo_data_root}/train/images/*.jpg")
        #yolo_test_images = sorted(Path(yolo_data_root).glob('test/images/*.jpg'))
        #detector.predict(yolo_test_images, conf=conf, iou=iou, visualize=True, imgsz=yolo_img_size, save_dir=f"{run_path}/yolo_inference_test")

        #logger.info("✅ YOLO inference test completed.")

        # 3️⃣ Evaluate performance
        #logger.info("Evaluating YOLO performance on validation set...")
        #summary = detector.evaluate_performance(data_yaml=yolo_yaml, imgsz=yolo_img_size, conf=conf, batch=16)
        #print(summary)
        logger.info(f"✅ YOLO best model ready on {device}")  
        #print("\n🔍 Analyzing YOLO Detection Coverage...")


        #Analyze detection coverage
        # coverage_results = evaluate_detection_coverage(
        #     detector=detector,
        #     image_paths=yolo_test_images,
        #     conf=conf,
        #     save_dir=f"{run_path}/coverage_analysis_yolo_{yolo_class_model}_class",
        #     logger=logger
        # )

    elif not os.path.exists(yolo_best_model_path):
        if enable_yolo_oversampling:
            logger.info("🔄 Creating balanced YOLO dataset...")
            #⭐ Oversample YOLO dataset
            balanced_yaml = oversample_yolo_dataset(
            data_root=yolo_data_root,
            target_per_class=yolo_target_per_class,
            output_dir=f"{yolo_data_root}_balanced",
            logger=logger
            )
            logger.info(f"✅ Balanced YOLO dataset created at {balanced_yaml}")
            yolo_yaml = balanced_yaml  # Use balanced dataset for training

        # 1️⃣ Train if needed
        logger.info("Starting YOLO training...")
        detector = DetectorWrapper(model_path=yolo_pretrained_version, device=device)
        detector.train(
                    data_yaml=yolo_yaml,
                    project=run_path, 
                    name='yolo_train', 
                    epochs=yolo_epochs, 
                    imgsz=yolo_img_size,
                    batch=yolo_batch_size,
                    patience=yolo_patience,
                    lr0=yolo_lr,
                    iou=yolo_iou)
        logger.info("✅ YOLO training completed.")
        if os.path.exists(yolo_best_model_path) and enable_yolo_finetuning:
            detector_finetune = DetectorWrapper(model_path=yolo_best_model_path, device=device)
            logger.info("Starting YOLO fine-tune training...")
            detector_finetune.train(
                        data_yaml=yolo_yaml,
                        epochs=50,
                        imgsz=yolo_img_size,
                        batch=yolo_batch_size,
                        lr0=0.001,
                        project=run_path,
                        name='yolo_finetune'
            )
            logger.info("✅ YOLO fine-tune training completed.")
            summary_finetune = detector_finetune.evaluate_performance(data_yaml=yolo_yaml, imgsz=yolo_img_size)
            print(summary_finetune)

        # 2️⃣ Inference test with visualization
        logger.info("Starting YOLO inference test...")
        if enable_yolo_finetuning and os.path.exists(yolo_finetune_model_path):
            detector = DetectorWrapper(model_path=yolo_finetune_model_path, device=device)
        else:
            detector = DetectorWrapper(model_path=yolo_best_model_path, device=device)
        val_images = glob(f"{yolo_data_root}/valid/images/*.jpg")
        detector.predict(val_images[:10], conf=conf, iou=iou, visualize=True, imgsz=yolo_img_size, save_dir=f"{run_path}/yolo_inference_test")

        logger.info("✅ YOLO inference test completed.")

        # 3️⃣ Evaluate performance
        logger.info("Evaluating YOLO performance on validation set...")
        summary = detector.evaluate_performance(data_yaml=yolo_yaml, imgsz=yolo_img_size)
        print(summary)

        print("\n🔍 Analyzing YOLO Detection Coverage...")
        # Get test images
        yolo_test_images = sorted(Path(yolo_data_root).glob('test/images/*.jpg'))


        # Analyze detection coverage
        # coverage_results = evaluate_detection_coverage(
        #     detector=detector,
        #     image_paths=yolo_test_images,
        #     conf=0.35,
        #     save_dir=f"{run_path}/coverage_analysis",
        #     logger=logger
        # )

    logger.info("✅ YOLO Detector setup completed.")

    print("\n🔍 Testing different confidence thresholds...")

    # for conf_test in [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45]:
    #     coverage = evaluate_detection_coverage(
    #         detector=detector,
    #         image_paths=yolo_test_images,
    #         conf=conf_test,
    #         save_dir=None,
    #         logger=None
    #     )
        
    #     print(f"conf={conf_test:.2f}: "
    #         f"Recall={coverage['overall_recall']*100:.1f}%, "
    #         f"Detected={coverage['detected']}/{coverage['total_gt']}")

    ####################
    # === Classifier ===
    ####################
    num_classes = 6

    # === Load or train detector first ===
    if not os.path.exists(yolo_best_model_path):
        logger.error("❌ Detector not trained! Train YOLO first.")
        return

    detector = DetectorWrapper(model_path=yolo_best_model_path, device=device)

    # === Prepare image paths ===
    train_img_dir = Path(classifier_data_root) / 'train' / 'images'
    train_image_paths = sorted([str(p) for p in train_img_dir.glob("*.jpg")])

    label_train_dir = Path(classifier_data_root) / 'train' / 'labels'
    label_train_paths = sorted([str(p) for p in label_train_dir.glob("*.txt")])

    test_images = sorted(Path(classifier_data_root).glob('test/images/*.jpg'))
    label_test_dir = Path(classifier_data_root) / 'test' / 'labels'

    # =============================
    # Training Strategy by Model
    # =============================
    if classifier_model_name == 'convnextv2_tiny' and enable_classifier_training:
        # ✅ DeiT: Contextual crops (see neighbors)
        logger.info("🔍 Transformer Strategy: Contextual crops with large padding")
        
        if os.path.exists(f"{gt_crops_dir}/meta.txt"):
            logger.info(f"🔁 Loading saved {classifier_model_name} contextual crops...")
            from dataset import CropFolderDataset
            train_ds = CropFolderDataset(f"{gt_crops_dir}/meta.txt", split='train', val_split=0.1, img_size=classifier_img_size)
            val_ds = CropFolderDataset(f"{gt_crops_dir}/meta.txt", split='val', val_split=0.1, img_size=classifier_img_size)
        else:
            # Extract GT crops with LARGE padding (20% - see context)
            crops_tensor, crop_classes = extract_crops_from_gt_labels(
                train_image_paths,
                crop_size=classifier_img_size,
                normalize=True,
                augment=False  # Light augmentation via padding variance
            )
            
            # Modify padding in function to 0.20 instead of 0.05
            # (You'd need to parameterize extract_crops_from_gt_labels)
            
            # Oversample
            crops_tensor, crop_classes = oversample_minority_classes(
                crops_tensor, crop_classes, target_per_class=classifier_target_per_class, logger=logger
            )

            # Save crops to disk for inspection
            if not os.path.exists(f"{gt_crops_dir}/meta.txt"):
                os.makedirs(gt_crops_dir, exist_ok=True)
                with open(f"{gt_crops_dir}/meta.txt", "w") as f:
                    for i, label in enumerate(crop_classes):
                        fname = f"gt_crop_{i:06d}_cls{label}.jpg"
                        # Denormalize and save
                        crop_np = crops_tensor[i].permute(1, 2, 0).cpu().numpy()
                        crop_np = crop_np * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
                        crop_np = (np.clip(crop_np, 0, 1) * 255).astype(np.uint8)
                        cv2.imwrite(f"{gt_crops_dir}/{fname}", cv2.cvtColor(crop_np, cv2.COLOR_RGB2BGR))
                        f.write(f"{fname}\t{label}\n")
            
            # Split
            from dataset import InMemoryCropsDataset
            N = len(crops_tensor)
            perm = torch.randperm(N)
            n_train = int(0.9 * N)
            train_idx, val_idx = perm[:n_train].tolist(), perm[n_train:].tolist()
            
            train_ds = InMemoryCropsDataset(crops_tensor[train_idx], [crop_classes[i] for i in train_idx])
            val_ds = InMemoryCropsDataset(crops_tensor[val_idx], [crop_classes[i] for i in val_idx])

    elif classifier_model_name == 'tf_efficientnetv2_l' and enable_classifier_training:
        # ✅ EfficientNet: Tight crops (focus on details)
        logger.info("🔬 EfficientNet Strategy: YOLO crops")
        mixed_crops_dir = f"{run_path}/{classifier_model_name}_yolo_crops"
        mixed_crops_meta = f"{mixed_crops_dir}/meta.txt"
        if os.path.exists(f"{mixed_crops_dir}/meta.txt"):
            logger.info("🔁 Loading saved EfficientNet crops...")
            from dataset import CropFolderDataset
            train_ds = CropFolderDataset(mixed_crops_dir, split='train', val_split=0.1, img_size=classifier_img_size)
            val_ds = CropFolderDataset(mixed_crops_dir, split='val', val_split=0.1, img_size=classifier_img_size)
        else:
            # Extract GT crops with TIGHT padding (3% - minimal context)
            # crops_tensor, crop_classes = extract_crops_from_gt_labels(
            #     train_image_paths,
            #     crop_size=classifier_img_size,
            #     normalize=True,
            #     augment=False
            # )

            # Extract YOLO crops
            crops_tensor, crop_classes = extract_clean_crops_for_classifier(
                detector=detector,
                image_paths=train_image_paths,
                crop_size=classifier_img_size,
                yolo_ratio=1.0,
                yolo_conf_thresh=0.25,
                normalize=True,
                logger=logger
            )
            
            if crops_tensor is None:
                logger.error("❌ Failed to generate crops!")
                return
            
            # Oversample
            # crops_tensor, crop_classes = oversample_minority_classes(
            #     crops_tensor, crop_classes, target_per_class=classifier_target_per_class, logger=logger
            # )
            
            # Save crops to disk for inspection
            if not os.path.exists(mixed_crops_dir):
                os.makedirs(mixed_crops_dir, exist_ok=True)
                with open(mixed_crops_meta, "w") as f:
                    for i, label in enumerate(crop_classes):
                        fname = f"YOLO_crop_{i:06d}_cls{label}.jpg"
                        # Denormalize and save
                        crop_np = crops_tensor[i].permute(1, 2, 0).cpu().numpy()
                        crop_np = crop_np * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
                        crop_np = (np.clip(crop_np, 0, 1) * 255).astype(np.uint8)
                        cv2.imwrite(f"{mixed_crops_dir}/{fname}", cv2.cvtColor(crop_np, cv2.COLOR_RGB2BGR))
                        f.write(f"{fname}\t{label}\n")

            # Split
            from dataset import InMemoryCropsDataset
            N = len(crops_tensor)
            perm = torch.randperm(N)
            n_train = int(0.9 * N)
            train_idx, val_idx = perm[:n_train].tolist(), perm[n_train:].tolist()
            
            train_ds = InMemoryCropsDataset(crops_tensor[train_idx], [crop_classes[i] for i in train_idx])
            val_ds = InMemoryCropsDataset(crops_tensor[val_idx], [crop_classes[i] for i in val_idx])

    elif classifier_model_name == 'mobilenetv4_conv_large' and enable_classifier_training:
        # ✅ MobileNet: MIXED CROPS (YOLO + GT)
        logger.info("🔀 MobileNet Strategy: 100% GT")
        # mixed_crops_dir = f"{run_path}/mobilenet_mixed_crops"
        # mixed_crops_path = f"{mixed_crops_dir}/meta.txt"
        # Extract GT crops with LARGE padding (20% - see context)
    
        # Oversample
        # crops_tensor, crop_classes = oversample_minority_classes(
        #     crops_tensor, crop_classes, target_per_class=classifier_target_per_class, logger=logger
        # )

        if os.path.exists(gt_crops_dir) and os.path.exists(f"{gt_crops_dir}/meta.txt"):
            logger.info("🔁 Loading saved MobileNet crops...")
            from dataset import CropFolderDataset
            train_ds = CropFolderDataset(f"{gt_crops_dir}", split='train', val_split=0.1, img_size=classifier_img_size)
            val_ds = CropFolderDataset(f"{gt_crops_dir}", split='val', val_split=0.1, img_size=classifier_img_size)
        else:
            # # ⭐ Extract MIXED crops
            # crops_tensor, crop_classes = extract_mixed_crops_for_training(
            #     detector=detector,
            #     image_paths=train_image_paths,
            #     crop_size=classifier_img_size,
            #     yolo_ratio=0.4,  # 40% YOLO, 60% GT
            #     yolo_conf_thresh=0.4,
            #     normalize=True,
            #     logger=logger
            # )
            
            # if crops_tensor is None:
            #     logger.error("❌ Failed to generate mixed crops!")
            #     return
            
            crops_tensor, crop_classes = extract_crops_from_gt_labels(
                train_image_paths,
                crop_size=classifier_img_size,
                normalize=True,
                augment=False  # Light augmentation via padding variance
            )
            
            # Oversample
            # crops_tensor, crop_classes = oversample_minority_classes(
            #     crops_tensor, crop_classes, target_per_class=classifier_target_per_class, logger=logger
            # )
            # Save to disk for inspection
            os.makedirs(gt_crops_dir, exist_ok=True)
            with open(f"{gt_crops_dir}/meta.txt", "w") as f:
                for i, label in enumerate(crop_classes):
                    fname = f"GT_crop_{i:06d}_cls{label}.jpg"
                    # Denormalize and save
                    crop_np = crops_tensor[i].permute(1, 2, 0).cpu().numpy()
                    crop_np = crop_np * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
                    crop_np = (np.clip(crop_np, 0, 1) * 255).astype(np.uint8)
                    cv2.imwrite(f"{gt_crops_dir}/{fname}", cv2.cvtColor(crop_np, cv2.COLOR_RGB2BGR))
                    f.write(f"{fname}\t{label}\n")
            
            # Split
            from dataset import InMemoryCropsDataset
            N = len(crops_tensor)
            perm = torch.randperm(N)
            n_train = int(0.9 * N)
            train_idx, val_idx = perm[:n_train].tolist(), perm[n_train:].tolist()
            
            train_ds = InMemoryCropsDataset(crops_tensor[train_idx], [crop_classes[i] for i in train_idx])
            val_ds = InMemoryCropsDataset(crops_tensor[val_idx], [crop_classes[i] for i in val_idx])

    else:
        logger.error(f"❌ Unknown model: {classifier_model_name} or not enabling training")

    # =============================
    # Train Classifier
    # =============================
    classifier_save_dir = f'{run_path}/{classifier_model_name}_training_checkpoints'
    classifier_model_path = f'{classifier_save_dir}/model_final.pth'
    classifier_train_images = sorted(Path(classifier_data_root).glob('train/images/*.jpg'))
    classifier_test_images = sorted(Path(classifier_data_root).glob('test/images/*.jpg'))
    if enable_classifier_training:
        if os.path.exists(classifier_model_path):
            logger.info("🔁 Found trained classifier model, skipping training...")
            classifier_model = FeatureClassifier(
                model_name=classifier_model_name,
                num_classes=6,
                pretrained=False,
                run_path=run_path
            )
            
            ckpt = torch.load(classifier_model_path, map_location=device, weights_only=False)
            if "model_state_dict" in ckpt:
                classifier_model.load_state_dict(ckpt["model_state_dict"])
            else:
                classifier_model.load_state_dict(ckpt)
            
            classifier_model.to(device).eval()
            logger.info(f"✅ Classifier model ready on {device}")
            # Evaluate
            # val_dataset = SolderDatasetClassify(classifier_data_root, split='valid', img_size=classifier_img_size)
            val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=2, pin_memory=True)
            classifier_eval_summary = classifier_model.evaluate(val_loader, device=device)

            logger.info("✅ Classifier training completed.")
        elif not os.path.exists(classifier_model_path) and enable_classifier_training:
            logger.info(f"=== Training mode: {classifier_model_name} Classifier ===")
            logger.info(f"Training classifier: classes={num_classes}")
            logger.info("Starting classifier training...")
            classifier_model = train_classifier(
                train_ds,
                val_ds,
                device=device,
                epochs=classifier_epochs,
                batch_size=classifier_batch_size,
                lr=classifier_lr,
                save_dir=classifier_save_dir,
                num_classes=num_classes,
                model_name=classifier_model_name,
                logger=logger
            )
            logger.info("✅ Classifier training completed.")
            classifier_model = FeatureClassifier(
                model_name=classifier_model_name,
                num_classes=num_classes,
                pretrained=False,
                run_path=run_path
            )
            
            ckpt = torch.load(classifier_model_path, map_location=device, weights_only=False)
            if "model_state_dict" in ckpt:
                classifier_model.load_state_dict(ckpt["model_state_dict"])
            else:
                classifier_model.load_state_dict(ckpt)
            
            classifier_model.to(device).eval()
            logger.info(f"✅ Classifier model ready on {device}")
            # Evaluate
            # val_dataset = SolderDatasetClassify(classifier_data_root, split='valid', img_size=classifier_img_size)
            val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=2, pin_memory=True)
            classifier_eval_summary = classifier_model.evaluate(val_loader, device=device)

            logger.info("✅ Classifier training completed.")


    ##################################
    # === MODE: Reinforce Learning ===
    ##################################
    if enable_RL:
        logger.info("=== Running RL Implementation ===")
        img_dir = Path(classifier_data_root) / 'valid' / 'images'
        images = [str(p) for p in sorted(img_dir.iterdir()) if p.suffix.lower() in ('.jpg', '.png', '.jpeg')]

        # === Load detector ===
        if enable_yolo_crop_finetuning and os.path.exists(yolo_finetune_model_path):
            detector = DetectorWrapper(model_path=yolo_finetune_model_path, device=device)
            logger.info("🔍 Using fine-tuned YOLO model for RL demo")
        else:
            detector = DetectorWrapper(model_path=yolo_best_model_path, device=device)
            logger.info("🔍 Using normal best YOLO model for RL demo")
        
        # === Load trained Classifier model ===
        if enable_yolo_crop_finetuning and os.path.exists(f'{run_path}/{classifier_model_name}_finetuned_checkpoints/model_final.pth'):
            best_classifier_path = f'{run_path}/{classifier_model_name}_finetuned_checkpoints/model_final.pth'
            logger.info("🔍 Using fine-tuned classifier model")
        else:
            best_classifier_path = classifier_model_path
            logger.info("🔍 Using GT-trained classifier model")

        classifier_model = FeatureClassifier(model_name=classifier_model_name, num_classes=6, pretrained=False, run_path=run_path)

        rl_online_demo(classifier_img_size, detector, classifier_model, images[:200], device=device, logger=logger)
        os.system(f"touch {run_path}/rl_implementation_completed")
        logger.info("✅ RL Implementation completed.")
    else:
        logger.info("Skipping RL Implementation...")

    #################################
    # === MODE: Ensemble Pipeline ===
    #################################
    logger.info("🎯 Running Ensemble Pipeline Evaluation...")
    
    if enable_ensemble_learning:
        logger.info("🔁 Found all ensemble model checkpoints.")
        # Load all models
        try:
            ensemble_models = load_ensemble_models(ensemble_configs, device=device, logger=logger)
            
            # # Create ensemble pipeline
            ensemble_pipeline = EnsemblePipeline(
                detector=detector,
                classifiers=ensemble_models,
                device=device,
                ensemble_method=ensemble_method  # Options: 'hard', 'soft', 'weighted'
            )

            # Run ensemble inference on test images
            # test_dir = Path(classifier_data_root) / "test" / "images"
            # test_paths = sorted(test_dir.glob("*.jpg"))
            # imgs_rgb = [cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB) for p in test_paths[:10]]
            
            # Inference
            # ensemble_results = ensemble_pipeline.infer_batch(
            #     imgs_rgb,
            #     yolo_conf=conf,
            #     iou=iou,
            #     crop_size=classifier_img_size,
            #     visualize=True,
            #     use_tta=True,  # Enable TTA for even better accuracy
            #     save_dir=f"{run_path}/ensemble_inference",
            #     logger=logger,
            #     yolo_imgsz=yolo_img_size
            # )
            
            # # Summarize
            # for i, r in enumerate(ensemble_results):
            #     logger.info(f"Ensemble Image {i} => {len(r)} detections")
            
            # Full evaluation
            # ensemble_eval = ensemble_pipeline.evaluate_pipeline(
            #     image_paths=test_paths,
            #     conf=conf,
            #     iou_thresh=iou,
            #     save_dir=f"{run_path}/ensemble_results",
            #     logger=logger,
            #     img_size=classifier_img_size
            # )
            
            # logger.info(f"Ensemble metrics:\n{json.dumps(ensemble_eval, indent=4)}")
            # logger.info("✅ Ensemble pipeline completed successfully.")
            split = 'test'
            #classifier_data_root = f'{work_dir}/datasets/augmented_set.v1i.yolov8'  # 6-class
            test_images = sorted(Path(classifier_data_root).glob(f'{split}/images/*.jpg'))
            label_test_dir = Path(classifier_data_root) / 'test' / 'labels'

            #1. Full pipeline evaluation with bottleneck analysis
            pipeline_results = evaluate_pipeline_with_coverage(
                pipeline=ensemble_pipeline,
                test_images=test_images,
                conf=conf,
                iou=iou,
                save_dir=f"{run_path}/pipeline_analysis_yolo_{yolo_class_model}class",
                logger=logger,
                img_size=classifier_img_size,
                gt_labels_root=classifier_data_root,
                yolo_imgsz=yolo_img_size,
                split=split,
                yolo_num_classes=yolo_class_model,
                use_center_match=True,
                use_tta=False,
                use_confusion_aware=False,
                use_cascading=True,
                cascading_high_conf=0.9,
                cascading_low_conf=0.3,
            )

            if enable_cascading_conf == True:
                cascading_results = evaluate_pipeline_with_cascading(
                    detector=detector,
                    classifiers=ensemble_models,
                    test_image_paths=test_images,
                    high_conf=high_conf,
                    low_conf=low_conf,
                    yolo_conf=conf,
                    yolo_iou=iou,
                    yolo_imgsz=yolo_img_size,
                    crop_size=classifier_img_size,
                    save_dir=f"{run_path}/cascading_pipeline_analysis_yolo_{yolo_class_model}class",
                    logger=logger,
                    label_root=label_test_dir
                )


            # all_results = evaluate_all_splits(
            #     pipeline=ensemble_pipeline,
            #     data_root=classifier_data_root,
            #     conf=conf,
            #     iou=iou,
            #     save_dir=f"{run_path}/pipeline_analysis_yolo_{yolo_class_model}class",
            #     logger=logger,
            #     img_size=classifier_img_size,
            #     splits=['test', 'valid', 'train'],
            #     yolo_num_classes=yolo_class_model,
            #     yolo_imgsz=yolo_img_size,
            #     use_center_match=True
            # )

            # 2. Visualization
            if enable_visualize_pipeline_predictions:
                visualize_pipeline_predictions(
                    pipeline=ensemble_pipeline,
                    test_images=test_images,
                    gt_labels_root=classifier_data_root,
                    save_dir=f"{run_path}/pipeline_analysis_yolo_{yolo_class_model}class",
                    conf=conf,
                    iou=iou,
                    img_size=classifier_img_size,
                    max_images=None,
                    logger=logger,
                    split=split,
                    yolo_num_classes=yolo_class_model,
                    yolo_imgsz=yolo_img_size,
                    use_center_match=True
                )
          
            if enable_single_model_comparison:
                ## Detailed individual model performance check (optional)
                logger.info("=" * 50)
                logger.info("📊 Individual Model Performance Check")
                logger.info("=" * 50)

                # Test each model individually
                individual_results = []

                for i, config in enumerate(ensemble_configs):
                    model_name = config['model_name']
                    checkpoint_path = config['checkpoint_path']
                    
                    logger.info(f"\n🔍 Testing {model_name}...")
                    
                    # Load single model
                    single_model = FeatureClassifier(
                        model_name=model_name,
                        num_classes=6,
                        pretrained=False
                    )
                    
                    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
                    if "model_state_dict" in ckpt:
                        single_model.load_state_dict(ckpt["model_state_dict"])
                    else:
                        single_model.load_state_dict(ckpt)
                    
                    single_model.to(device).eval()
                    
                    # Create single-model pipeline
                    single_pipeline = TwoStagePipeline(
                        detector=detector,
                        classifier=single_model,
                        device=device
                    )
                    
                    # Evaluate
                    # single_eval = single_pipeline.evaluate_pipeline(
                    #     image_paths=test_paths,
                    #     conf=conf,
                    #     iou_thresh=iou,
                    #     save_dir=f"{run_path}/{model_name}_single_eval",
                    #     logger=logger,
                    #     img_size=classifier_img_size
                    # )

                    pipeline_results = evaluate_pipeline_with_coverage(
                        pipeline=single_pipeline,
                        test_images=classifier_test_images,
                        conf=conf,
                        save_dir=f"{run_path}/pipeline_analysis_{model_name}",
                        logger=logger,
                        gt_labels_root=classifier_data_root,
                        img_size=classifier_img_size,
                        yolo_imgsz=yolo_img_size,
                        yolo_num_classes=yolo_class_model,
                        use_center_match=True
                    )
                            
                    # acc = single_eval['Classifier']['accuracy']
                    # individual_results.append({
                    #     'model': model_name,
                    #     'accuracy': acc
                    # })
                    
                    # logger.info(f"✅ {model_name}: {acc*100:.2f}%")

                # Summary
                # logger.info("\n" + "=" * 50)
                # logger.info("📈 Model Comparison Summary")
                # logger.info("=" * 50)

                # for result in sorted(individual_results, key=lambda x: x['accuracy'], reverse=True):
                #     logger.info(f"   {result['model']}: {result['accuracy']*100:.2f}%")

                # best_single = max(individual_results, key=lambda x: x['accuracy'])
                # logger.info(f"\n🏆 Best Single Model: {best_single['model']} ({best_single['accuracy']*100:.2f}%)")
                # logger.info(f"🎯 Ensemble: {ensemble_eval['Ensemble_Classifier']['accuracy']*100:.2f}%")
                # logger.info(f"📊 Improvement: +{(ensemble_eval['Ensemble_Classifier']['accuracy'] - best_single['accuracy'])*100:.2f}%")
            
        except Exception as e:
            logger.error(f"❌ Ensemble failed: {e}")
            logger.info("Continuing with single-model pipeline...")
    else:
        logger.info("❌ Ensemble learning disabled or model checkpoints missing, skipping...")


    #############################
    #=== MODE: XGBOOST ==========
    #############################
    # convnextv2 = load_classifier('convnextv2_tiny', convnextv2_path)
    # efficientnet = load_classifier('tf_efficientnetv2_m', efficientnet_path)
    # mobilenet = load_classifier('mobilenetv4_conv_large', mobilenet_path)
    # deit = load_classifier('deit_base_patch16_224', deit_path)
    # #convnext = load_classifier('convnext_small', convnext_small_path)
    # classifier_models = [convnextv2, efficientnet, deit, mobilenet]
    # 1. Train XGBoost ensemble
    if not os.path.exists(f'{run_path}/xgboost_ensemble/xgboost_ensemble.pkl') and enable_xgboost_training:
        pipeline = train_xgboost_ensemble(
            detector=detector,
            classifiers=classifier_models,
            train_images=classifier_train_images,
            gt_labels_root=classifier_data_root,
            save_dir=f'{run_path}/xgboost_ensemble',
            model_names=['ConvNeXtV2', 'EfficientNetV2', 'DeiT'],
            conf=conf,
            iou=iou,
            crop_size=classifier_img_size,
            yolo_imgsz=yolo_img_size,
            device='cuda',
            logger=logger,
            tune_params=True,   # Tune hyperparameters (slower)
            use_cv=True,        # Use cross-validation
            n_folds=5
        )
        # 2. So sánh với weighted voting
        results = compare_ensemble_methods(
            detector=detector,
            classifiers=classifier_models,
            test_images=test_images,
            gt_labels_root=classifier_data_root,
            xgb_model_path=f'{run_path}/xgboost_ensemble/xgboost_ensemble.pkl',
            conf=conf,
            iou=iou,
            logger=logger
        )
    else:
        logger.info("Found XGBoost Ensemble model, no need to train.")
        # 2. So sánh với weighted voting
        # results = compare_ensemble_methods(
        #     detector=detector,
        #     classifiers=classifier_models,
        #     test_images=test_images,
        #     gt_labels_root=classifier_data_root,
        #     xgb_model_path=f'{run_path}/xgboost_ensemble/xgboost_ensemble.pkl',
        #     conf=conf,
        #     iou=iou,
        #     logger=logger
        # )

    #############################    
    #=== MODE: WHOLE PIPELINE ===
    #############################
    if enable_single_model_pipeline_evaluation:
        logger.info("🚀 Running integrated inference pipeline...")
        
        # === Load detector ===
        if enable_yolo_finetuning and os.path.exists(yolo_finetune_model_path):
            detector = DetectorWrapper(model_path=yolo_finetune_model_path, device=device)
        else:
            detector = DetectorWrapper(model_path=yolo_best_model_path, device=device)

        # === Load trained Classifier model ===
        if enable_yolo_crop_finetuning and os.path.exists(f'{run_path}/{classifier_model_name}_finetuned_checkpoints/model_final.pth'):
            best_classifier_path = f'{run_path}/{classifier_model_name}_finetuned_checkpoints/model_final.pth'
            logger.info("🔍 Using fine-tuned classifier model")
        else:
            best_classifier_path = classifier_model_path
            logger.info("🔍 Using GT-trained classifier model")

        classifier_model = FeatureClassifier(model_name=classifier_model_name, num_classes=6, pretrained=False, run_path=run_path)
        ckpt = torch.load(best_classifier_path, map_location=device, weights_only=False)
        if "model_state_dict" in ckpt:
            classifier_model.load_state_dict(ckpt["model_state_dict"])
        elif "model" in ckpt:
            classifier_model.load_state_dict(ckpt["model"])
        else:
            classifier_model.load_state_dict(ckpt)

        classifier_model.to(device).eval()
        logger.info(f"✅ Classifier model ready on {device}")

        # === Build two-stage pipeline ===
        pipeline = TwoStagePipeline(detector=detector, classifier=classifier_model, device=device)

        # === Prepare test images ===
        test_dir = Path(yolo_data_root) / "test" / "images"
        test_paths = sorted(test_dir.glob("*.jpg"))
        imgs_rgb = [cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB) for p in test_paths[:10]]

        # === Run pipeline inference ===
        results = pipeline.infer_batch(imgs_rgb, yolo_conf=conf, iou=iou, crop_size=224, 
                                visualize=True, use_tta=True, yolo_imgsz=yolo_img_size)  # ✅ Enable TTA

        # === Summarize results ===
        for i, r in enumerate(results):
            logger.info(f"Image {i} => {len(r)} detections")

        logger.info("🎯 Integrated pipeline inference completed successfully.")

        # === Evaluate entire pipeline (optional, if you add this function) ===
        if hasattr(pipeline, 'evaluate_pipeline'):
            pipeline_eval = pipeline.evaluate_pipeline(
                image_paths=test_paths,
                conf=conf,
                iou_thresh=iou,
                save_dir=run_path,
                logger=logger,
                img_size=classifier_img_size,
            )
            logger.info(f"Full pipeline metrics:\n{json.dumps(pipeline_eval, indent=4)}")
        
        # Full pipeline evaluation with bottleneck analysis
        pipeline_results = evaluate_pipeline_with_coverage(
            pipeline=pipeline,
            test_images=test_images,
            conf=conf,
            save_dir=f"{run_path}/pipeline_analysis",
            logger=logger,
            gt_labels_root=classifier_data_root,
            img_size=classifier_img_size
        )

if __name__ == "__main__":
    main()
