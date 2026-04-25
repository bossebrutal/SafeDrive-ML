import os
import glob
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
import sys
import csv
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import matplotlib.ticker as ticker
import random
import math
from collections import defaultdict
from tqdm import tqdm
from PIL import Image, ImageDraw
import argparse
from torch.optim.lr_scheduler import LambdaLR, CosineAnnealingLR


# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

# Try importing optional dependencies
try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    ALBUMENTATIONS_AVAILABLE = True
    print("✅ Albumentations available")
except ImportError:
    print("⚠️  Albumentations not available, using torchvision transforms only")
    ALBUMENTATIONS_AVAILABLE = False

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
    print("✅ TensorBoard available")
except ImportError:
    print("⚠️  TensorBoard not available, skipping tensorboard logging")
    TENSORBOARD_AVAILABLE = False

# Import our modules
from src.dataset_lane import LaneDataset, create_lane_labels_from_row_anchors, GRIDDING_NUM, NUM_LANES, IMG_HEIGHT, IMG_WIDTH, NUM_ROW_ANCHORS, ROW_ANCHORS
from src.lane_model import LaneModel

matplotlib.use('Agg')

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

# --- DEVICE ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- CONFIGURATION ---
NUM_EPOCHS = 60
BATCH_SIZE = 4
LEARNING_RATE = 6e-4 # head = 4e-4, backbone = 4e-5
LR_BACKBONE = 5e-5
WEIGHT_DECAY = 1e-2
GRAD_CLIP_NORM = 0.5
WARMUP_EPOCHS = 5
WARMUP_FACTOR = 0.1
DROPOUT_RATE = 0.1

# Early stopping
PATIENCE = 10
MIN_DELTA = 2e-4


# --- DATA PATHS ---
train_dirs = [
   
    # Motorväg 100
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_motorväg100_1_59.19478_18.13729_04',
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_motorväg100_påfartregn_59.06920_18.06256_30',
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_motorväg100_73regn8röd_59.07639_18.07383_40',
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_motorväg100_73regn9röd_59.09111_18.09308_41',
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_motorväg100_2_59.15472_18.15508_07',
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_motorväg100_3_59.13692_18.15838_08',
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_motorväg100_4_avfart_59.12278_18.13302_09',
    '../safedrive-dashcam-annotations/annotations/250702/250702_motorväg100_port73_farstav_x1_kväll',
    '../safedrive-dashcam-annotations/annotations/250625/250625_motorväg100_73länna',
    '../safedrive-dashcam-annotations/annotations/250702/250702_motorväg100_förbiberga_x1',
    '../safedrive-dashcam-annotations/annotations/250717/250717_motorväg100_mölnvik_rondell_hem_x1_sol',
    '../safedrive-dashcam-annotations/annotations/250717/250717_motorväg100_värmdöleden_avfart_insjön_mot_stan_x1_sol',
    '../safedrive-dashcam-annotations/annotations/250724/250724_motorväg100_73_mot_nynäs_x1_sol',
    '../safedrive-dashcam-annotations/annotations/250717/250717_motorväg100_saltisleden_till_fiskis_x1_sol',
    '../safedrive-dashcam-annotations/annotations/250717/250717_motorväg100_bygg_ole_till_saltis_x1_sol',
    '../safedrive-dashcam-annotations/annotations/250717/250717_motorväg100_farstabro_mot_mölnvik_x1_färdiga_sol',
    '../safedrive-dashcam-annotations/annotations/250714/250714_motorväg100_mot_nynäs_x1_mulet',
    '../safedrive-dashcam-annotations/annotations/250724/250724_motorväg100_påfart_VH_sensol',
    '../safedrive-dashcam-annotations/annotations/250702/250702_motorväg100_VH_avfartberga_x1',
    '../safedrive-dashcam-annotations/annotations/250619/250619_motorväg100_påfartberga_520',
    '../safedrive-dashcam-annotations/annotations/250619/250619_motorväg100_avfart_VH_520',
    '../safedrive-dashcam-annotations/annotations/250619/250619_motorväg100_va73_mot_länna_520',
    '../safedrive-dashcam-annotations/annotations/250804/250804_motorväg100_73_avfart_segersäng_520',
    '../safedrive-dashcam-annotations/annotations/250804/250804_motorväg100_påfart_landsort_73_520',
    '../safedrive-dashcam-annotations/annotations/250804/250804_motorväg100_dalarö_mot_stan_vägarbete_kväll_520',
    '../safedrive-dashcam-annotations/annotations/250804/250804_motorväg100_värmdöv_avfart_orminge_sol_520',
    

    # Motorväg 70
    '../safedrive-dashcam-annotations/annotations/250625/250625_motorväg70_centralbron',
    '../safedrive-dashcam-annotations/annotations/250625/250625_motorväg70_gullmarsplan',
    '../safedrive-dashcam-annotations/annotations/250702/250702_motorväg70_globen_centralbron_x1_kväll',
    '../safedrive-dashcam-annotations/annotations/250625/250625_motorväg70_73_sköndal',
    '../safedrive-dashcam-annotations/annotations/250702/250702_motorväg70_farstav_sköndal_x1_kväll',
    '../safedrive-dashcam-annotations/annotations/250705/250705_motorväg70_lidingö_påfart_bron_x1_regn',
    '../safedrive-dashcam-annotations/annotations/250706/250706_motorväg70_värmdöleden_x1_kväll',
    '../safedrive-dashcam-annotations/annotations/250619/250619_motorväg70_södra_länken',
    '../safedrive-dashcam-annotations/annotations/250717/250717_motorväg70_danvikstull_mot_forum_x1_färdiga_sol',
    '../safedrive-dashcam-annotations/annotations/250720/250720_motorväg70_sköndal_skogås_x1_sol',
    '../safedrive-dashcam-annotations/annotations/250725/250725_motorväg70_huddingevägen_x1_sol',
    '../safedrive-dashcam-annotations/annotations/250725/250725_motorväg70_226_alvsjömässan_x1_sol',
    '../safedrive-dashcam-annotations/annotations/250625/250625_motorväg70_73_farstaavfart',
    '../safedrive-dashcam-annotations/annotations/250725/250725_motorväg70_226_polis_x1_sol',
    '../safedrive-dashcam-annotations/annotations/250702/250702_motorväg70_globen_farstav_x1',
    '../safedrive-dashcam-annotations/annotations/250705/250705_motorväg70_centralbron_x1_regn',
    '../safedrive-dashcam-annotations/annotations/250724/250724_motorväg70_farsta_mot_stan_x1_sensol',
    '../safedrive-dashcam-annotations/annotations/250731/250731_motorväg70_påfart_essingeleden_x1',
    '../safedrive-dashcam-annotations/annotations/250731/250731_motorväg70_norra_länken_mot_norrtälje_x1',
    '../safedrive-dashcam-annotations/annotations/250721/250721_motorväg70_farsta_globen_x1_kväll',
    '../safedrive-dashcam-annotations/annotations/250619/250619_motorväg70_västberga_vänsterfil',
    '../safedrive-dashcam-annotations/annotations/250619/250619_motorväg70_påfarte4_sätra',
    '../safedrive-dashcam-annotations/annotations/250804/250804_motorväg70_kaffeb_sol_520',

    # Landsväg 70
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_70gbhagarregn2_59.10478_18.18671_49',
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_70golfbanaregn1_59.11608_18.18978_48',
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_70regn6vägarbete_59.09322_18.13531_55',
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_70_stallet_regn_ljust_520',
    '../safedrive-dashcam-annotations/annotations/250702/250702_70_VH_till_mv_x1_kväll',
    '../safedrive-dashcam-annotations/annotations/250802/250802_70_mot_bullandö_sol_x1',

    # Landsväg 60
    '../safedrive-dashcam-annotations/annotations/250625/250625_60_stavsvägen',
    '../safedrive-dashcam-annotations/annotations/250625/250625_60_rondell_stavsvägen1',
    '../safedrive-dashcam-annotations/annotations/250702/250702_60_stavsvägen1_x1',
    '../safedrive-dashcam-annotations/annotations/250705/250705_60_längs_spår_lidingö_x1_regn',
    '../safedrive-dashcam-annotations/annotations/250720/250720_60_gålövägen_x1_sol',

    # 40/50 väg
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_40tungskola_59.10906_18.04773_68',
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_40skolan_59.10098_18.04726_24',
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_40xlbygg_59.12134_18.08344_65',
    '../safedrive-dashcam-annotations/annotations/250702/250702_40_tungelstaskola_x1_kväll',
    '../safedrive-dashcam-annotations/annotations/250706/250706_40_hemköp_fregattbacken_x1_kväll_färdiga',

    # residential areas 30
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_30gulf_59.10603_18.04176_69',
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_30bostadsområde_59.11937_18.10778_59',
    '../safedrive-dashcam-annotations/annotations/250702/250702_30_villaområde_x1_kväll',
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_30sommarstugor1_59.08386_18.16866_52',
    '../safedrive-dashcam-annotations/annotations/250705/250705_30_bostadsområde_putsade_hus_x1_regn',
    '../safedrive-dashcam-annotations/annotations/250706/250706_30_bostadsomr_norrstigen_x1_kväll',


    # ------------------------------------------------------------------------------------------#

    # TOMMA BILDER NEDAN!!

    # Motorväg 100
    '../safedrive-dashcam-annotations/annotations/250717/250717_motorväg100_st1_värmdö_mark_x1_sol_tomma',
    '../safedrive-dashcam-annotations/annotations/250702/250702_motorväg100_tomma_bilder',

    # Motorväg 70
    '../safedrive-dashcam-annotations/annotations/250625/250625_60_stavsvägen1_tomma',
    '../safedrive-dashcam-annotations/annotations/250619/250619_motorväg70_sätra_kia_tomma',

    # 40 / 50 väg
    '../safedrive-dashcam-annotations/annotations/250717/250717_50_tippen_saltis_statoil_park_återvin_tomma_x1_sol',
    '../safedrive-dashcam-annotations/annotations/250625/250625_40_korsning_rondell_tomma_bilder',
    '../safedrive-dashcam-annotations/annotations/250720/250720_40_VHTUNNELBANA_tomma_x1_sol',
    '../safedrive-dashcam-annotations/annotations/250619/250619_40_ica_korsning_tomma_bilder',

    # 30 residential areas
    '../safedrive-dashcam-annotations/annotations/250702/250702_30_gulf_x1_kväll_tomma_bilder',
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_30villaområde_59.10197_18.03590_19_tomma_bilder',
    '../safedrive-dashcam-annotations/annotations/250619/250619_30_bostadsomr_emelie_520_tomma_bilder',
    '../safedrive-dashcam-annotations/annotations/250705/250705_30_bostadsomr_lidingö_puts_hus_x1_regn_tomma',
]

val_dirs = [

    # Motorväg 100
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_motorväg100_73regn1_59.05843_18.01211_32_val',
    '../safedrive-dashcam-annotations/annotations/250619/250619_motorväg100_påfartberga_mulet_val',
    '../safedrive-dashcam-annotations/annotations/250702/250702_motorväg100_påfart_VH_x1_kväll_val',
    '../safedrive-dashcam-annotations/annotations/250625/250625_motorväg100_länna_vega_val',
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_motorväg100_regnlastbil_59.06276_18.04263_31_val',
    '../safedrive-dashcam-annotations/annotations/250702/250702_motorväg100_motnynäs_avfart_x1_val',
    '../safedrive-dashcam-annotations/annotations/250717/250717_motorväg100_nya_skurubron_mot_värmdö_x1_sol_val',
    '../safedrive-dashcam-annotations/annotations/250625/250625_motorväg100_73_port73_regn_val',
    '../safedrive-dashcam-annotations/annotations/250724/250724_motorväg100_mot_nynäs_x1_sol_val',
    '../safedrive-dashcam-annotations/annotations/250720/250720_motorväg100_skogås_dalarö_x1_sol_val',
    '../safedrive-dashcam-annotations/annotations/250717/250717_motorväg100_påfart_värmdö_mark_mot_stan_x1_sol_val',

    # Motorväg 70
    '../safedrive-dashcam-annotations/annotations/250625/250625_motorväg70_73_hem_val',
    '../safedrive-dashcam-annotations/annotations/250702/250702_motorväg70_centralbron_x1_kväll_val',
    '../safedrive-dashcam-annotations/annotations/250705/250705_motorväg70_start_lidingöbron_x1_regn_val',
    '../safedrive-dashcam-annotations/annotations/250706/250706_motorväg70_skuru_hem_x1_kväll_val',
    '../safedrive-dashcam-annotations/annotations/250619/250619_motorväg70_infart_södralänken_trafik_färdiga_val',
    '../safedrive-dashcam-annotations/annotations/250706/250706_motorväg70_avfart_orminge_x1_kväll_färdiga_val',
    '../safedrive-dashcam-annotations/annotations/250725/250725_motorväg70_226_alvsjö_x1_sol_val',
    '../safedrive-dashcam-annotations/annotations/250731/250731_motorväg70_huddingevägen_mot_södra_länken_x1_val',
    '../safedrive-dashcam-annotations/annotations/250731/250731_motorväg70_södralänken_mot_essingeleden_x1_val',
    '../safedrive-dashcam-annotations/annotations/250731/250731_motorväg70_kaffebacken_mot_stan_x1_val',
    '../safedrive-dashcam-annotations/annotations/250619/250619_motorväg70_sätra_mulet_val',    

    # Landsväg 70
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_70regn3nyasfalt_59.12739_18.18119_46_val',
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_70regn1_59.12152_18.14524_44_val',
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_70regn4skog_59.09444_18.17923_50_val',

    # Landsväg 60
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_60_40utanmittlinje_59.09585_18.10454_12_val',
    '../safedrive-dashcam-annotations/annotations/250623/250623_60_utan_linjer_val',
    '../safedrive-dashcam-annotations/annotations/250720/250720_60_gålövägen_samt_tungelstavägen_sol_val',

    # 40/50 väg
    '../safedrive-dashcam-annotations/annotations/250702/250702_40_tungelstavägen_x1_kväll_val',
    '../safedrive-dashcam-annotations/annotations/250625/250625_40skolan_regn_val',
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_40huvudled_59.11001_18.11554_57_val',
    '../safedrive-dashcam-annotations/annotations/20180625/20180625_40tungelstac_59.10319_18.04581_23_val',
    '../safedrive-dashcam-annotations/annotations/250706/250706_40_30_lännersta_x1_kväll_val',
    '../safedrive-dashcam-annotations/annotations/250705/250705_50_lidingö_elfvikvägen_x1_regn_val',

    # 30 residential areas
    '../safedrive-dashcam-annotations/annotations/250623/250623_30bostadsområde_val',
    '../safedrive-dashcam-annotations/annotations/250702/250702_30_bostadsområde_x1_val',
    '../safedrive-dashcam-annotations/annotations/250702/250702_30_villaområde_x2_kväll_val',
    '../safedrive-dashcam-annotations/annotations/250619/250619_30_bostadsomr_520_val',
    '../safedrive-dashcam-annotations/annotations/250705/250705_30_bostadsområde_lidingö_x1_regn_val',
]

# CREATE DATASET
def gather_image_label_pairs(dirs):
    """Gather image and label file pairs from directories"""
    image_paths = []
    label_paths = []
    
    for d in dirs:
        if not os.path.exists(d):
            print(f"⚠️  Directory not found: {d}")
            continue
            
        pngs = sorted(glob.glob(os.path.join(d, "*.png")))
        for png in pngs:
            base = os.path.splitext(os.path.basename(png))[0]
            json_path = os.path.join(d, base + ".json")
            if os.path.exists(json_path):
                image_paths.append(png)
                label_paths.append(json_path)
            else:
                print(f"⚠️  No label for: {png}")
    
    return image_paths, label_paths

def linear_warmup_lambda(epoch):
    if epoch < WARMUP_EPOCHS:
        return float(epoch + 1) / float(WARMUP_EPOCHS)
    else:
        return 1.0
    
# --- TRAINING TRANSFORMS ---
def get_train_transform():
    if ALBUMENTATIONS_AVAILABLE:
        return A.Compose([
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.5, contrast_limit=0.4, p=0.5),
            A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=10, p=0.5),
            A.RandomGamma(gamma_limit=(80, 120), p=0.4),
            A.ChannelShuffle(p=0.4),
            A.RGBShift(r_shift_limit=10, g_shift_limit=10, b_shift_limit=10, p=0.5),
            A.OneOf([
                A.MotionBlur(blur_limit=5, p=0.6),
                A.GaussianBlur(blur_limit=5, p=0.6),
                A.GaussNoise(std_range=(0.1, 0.5), p=0.6),
                A.RandomFog(fog_coef_range=(0.1, 0.3), alpha_coef=0.08, p=0.6),
            ], p=0.5),
            A.Affine(
                scale=(0.95, 1.05),
                translate_percent=(-0.05, 0.05),
                rotate=(-2, 2),
                shear=(-2, 2),
                p=0.4
            ),
            A.Perspective(scale=(0.02, 0.05), p=0.3),
            A.RandomRain(rain_type='drizzle', brightness_coefficient=0.2, drop_width=1, drop_length=10, p=0.5),
            A.RandomShadow(shadow_roi=(0, 0.5, 1, 1), num_shadows_limit=(1, 2), shadow_dimension=5, p=0.4),
            A.CLAHE(clip_limit=2.0, tile_grid_size=(8,8), p=0.4),
            A.GridDistortion(num_steps=5, distort_limit=0.3, p=0.4),
            A.CoarseDropout(num_holes_range=(8, 8), hole_height_range=(8, 8), hole_width_range=(16, 16), p=0.4),
            A.Resize(IMG_HEIGHT, IMG_WIDTH),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((IMG_HEIGHT, IMG_WIDTH)),
            transforms.RandomHorizontalFlip(p=0.15),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05),
            transforms.RandomRotation(degrees=2),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

# Minimal validation transform
def get_val_transform():
    """Validation: only resize and normalize, no random augmentations"""
    if ALBUMENTATIONS_AVAILABLE:
        return A.Compose([
            A.Resize(IMG_HEIGHT, IMG_WIDTH),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((IMG_HEIGHT, IMG_WIDTH)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

# COMPUTE LANE METRICS
def compute_lane_metrics(pred_logits, labels, griding_num, tolerance=3):
    """
    Compute relaxed IoU, per-lane accuracy, total accuracy, F1, and confusion matrix for a batch.
    Args:
        pred_logits: [B, NUM_LANES, NUM_ROW_ANCHORS, GRIDDING_NUM+1] (raw logits)
        labels: [B, NUM_LANES, NUM_ROW_ANCHORS] (int, GT grid index or griding_num for no lane)
        griding_num: int, number of grid steps (last index = no lane)
        tolerance: int, relaxed IoU tolerance (in grid steps)
    Returns:
        metrics: dict with keys: 'relaxed_iou', 'per_lane_acc', 'total_acc', 'f1', 'tp', 'fp', 'fn', 'tn', 'confidences'
    """
    B, N, A, C = pred_logits.shape
    device = pred_logits.device
    # Softmax for confidence
    probs = torch.softmax(pred_logits, dim=-1)  # [B, N, A, C]
    pred_grid = pred_logits.argmax(dim=-1)      # [B, N, A]
    gt_grid = labels                            # [B, N, A]
    # Confidence: probability of predicted class (not 'no lane')
    pred_conf = probs.gather(-1, pred_grid.unsqueeze(-1)).squeeze(-1)  # [B, N, A]
    # Mask for valid GT (lane exists)
    valid_mask = (gt_grid != griding_num)
    pred_lane_mask = (pred_grid != griding_num)
    # Relaxed correct: prediction within tolerance of GT, and both not 'no lane'
    relaxed_correct = (pred_lane_mask & valid_mask & (torch.abs(pred_grid - gt_grid) <= tolerance))
    # Per-lane accuracy
    per_lane_acc = []
    per_lane_relaxed_iou = []
    tp = fp = fn = tn = 0
    for lane in range(N):
        lane_valid = valid_mask[:, lane, :]
        lane_pred = pred_lane_mask[:, lane, :]
        lane_relaxed = relaxed_correct[:, lane, :]
        # Accuracy: correct / GT lane points
        n_gt = lane_valid.sum().item()
        n_correct = lane_relaxed.sum().item()
        acc = n_correct / n_gt if n_gt > 0 else 0.0
        per_lane_acc.append(acc)
        # Relaxed IoU: intersection / union (for lane points)
        union = (lane_valid | lane_pred).sum().item()
        intersection = lane_relaxed.sum().item()
        iou = intersection / union if union > 0 else 0.0
        per_lane_relaxed_iou.append(iou)
        # Confusion matrix (per anchor):
        # TP: pred lane, GT lane, correct (within tol)
        # FP: pred lane, GT no lane
        # FN: pred no lane, GT lane
        # TN: pred no lane, GT no lane
        tp += ((lane_pred & lane_valid & (torch.abs(pred_grid[:, lane, :] - gt_grid[:, lane, :]) <= tolerance)).sum().item())
        fp += ((lane_pred & ~lane_valid).sum().item())
        fn += ((~lane_pred & lane_valid).sum().item())
        tn += ((~lane_pred & ~lane_valid).sum().item())
    # Total accuracy
    total_acc = sum([relaxed_correct[:, lane, :].sum().item() for lane in range(N)]) / (valid_mask.sum().item() + 1e-8)
    # Mean relaxed IoU
    relaxed_iou = sum(per_lane_relaxed_iou) / N
    # F1 score (macro over lanes)
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8) if (precision + recall) > 0 else 0.0
    metrics = {
        'relaxed_iou': relaxed_iou,
        'per_lane_acc': per_lane_acc,
        'total_acc': total_acc,
        'f1': f1,
        'tp': tp,
        'fp': fp,
        'fn': fn,
        'tn': tn,
        'confidences': pred_conf.detach().cpu().numpy(),
    }
    return metrics

# --- Plot confusion counts ---
def plot_confusion_counts(tp, fp, fn, tn, epoch, save_dir="visualizations"):
    """Plot TP, FP, FN, TN as a bar plot for the epoch."""
    import matplotlib.pyplot as plt
    os.makedirs(save_dir, exist_ok=True)
    plt.figure(figsize=(6,4))
    counts = [tp, fp, fn, tn]
    labels = ['TP', 'FP', 'FN', 'TN']
    colors = ['green', 'red', 'orange', 'gray']
    plt.bar(labels, counts, color=colors)
    plt.title(f'Confusion Counts (Epoch {epoch})')
    for i, v in enumerate(counts):
        plt.text(i, v + max(counts)*0.01, str(int(v)), ha='center', va='bottom', fontsize=12)
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'epoch_{epoch:03d}_confusion_counts.png'), dpi=120)
    plt.close()

# --- VISUALIZATION FUNCTIONS ---
def visualize_lanes_with_confidence(image_tensor, gt_labels, pred_grid, pred_conf, row_anchors, griding_num, img_width, colors=None, title=None, save_path=None):
    """
    Overlay all lanes in one image, color-coded, with confidence as color/alpha.
    - image_tensor: [3, H, W] (torch.Tensor)
    - gt_labels: [num_lanes, num_row_anchors] (int)
    - pred_grid: [num_lanes, num_row_anchors] (int)
    - pred_conf: [num_lanes, num_row_anchors] (float, 0-1)
    """
    if colors is None:
        colors = ['red', 'green', 'blue', 'yellow', 'magenta', 'cyan', 'orange', 'lime']
    img_np = image_tensor.permute(1,2,0).cpu().numpy()
    img_vis = (img_np * np.array([0.229,0.224,0.225]) + np.array([0.485,0.456,0.406]))
    img_vis = np.clip(img_vis, 0, 1)
    plt.figure(figsize=(8,6))
    plt.imshow(img_vis)
    num_lanes = gt_labels.shape[0]
    num_anchors = gt_labels.shape[1]
    if len(row_anchors) != num_anchors:
        print(f"⚠️  Mismatch: len(row_anchors)={len(row_anchors)} vs gt_labels.shape[1]={num_anchors}. Using min.")
    anchor_range = min(len(row_anchors), num_anchors)
    # GT lanes (all lanes, green, follow row anchors exactly)
    gt_label_set = False
    for lane_idx in range(num_lanes):
        xs, ys = [], []
        for anchor_idx in range(anchor_range):
            anchor_y = row_anchors[anchor_idx]
            x_grid = gt_labels[lane_idx, anchor_idx]
            if x_grid != -1 and x_grid != griding_num:
                x = int(round(x_grid * img_width / griding_num))
                xs.append(x)
                ys.append(anchor_y)
            else:
                if len(xs) > 1:
                    label = 'GT' if not gt_label_set else None
                    plt.plot(xs, ys, color='lime', linewidth=2, alpha=0.7, label=label)
                    gt_label_set = gt_label_set or (label is not None)
                xs, ys = [], []
        if len(xs) > 1:
            label = 'GT' if not gt_label_set else None
            plt.plot(xs, ys, color='lime', linewidth=2, alpha=0.7, label=label)
            gt_label_set = gt_label_set or (label is not None)
    # Predicted lanes (color-coded, confidence as alpha, follow row anchors exactly)
    pred_label_set = [False] * num_lanes
    for lane_idx in range(num_lanes):
        xs, ys, confs = [], [], []
        for anchor_idx in range(anchor_range):
            anchor_y = row_anchors[anchor_idx]
            x_grid = pred_grid[lane_idx, anchor_idx]
            conf = pred_conf[lane_idx, anchor_idx]
            if x_grid != griding_num:
                x = int(round(x_grid * img_width / griding_num))
                xs.append(x)
                ys.append(anchor_y)
                confs.append(conf)
            else:
                if len(xs) > 1:
                    label = f'Pred {lane_idx+1}' if not pred_label_set[lane_idx] else None
                    plt.plot(xs, ys, color=colors[lane_idx%len(colors)], linestyle='--', linewidth=2, alpha=0.7, label=label)
                    plt.scatter(xs, ys, c=confs, cmap='Reds', s=30, alpha=0.7)
                    pred_label_set[lane_idx] = pred_label_set[lane_idx] or (label is not None)
                xs, ys, confs = [], [], []
        if len(xs) > 1:
            label = f'Pred {lane_idx+1}' if not pred_label_set[lane_idx] else None
            plt.plot(xs, ys, color=colors[lane_idx%len(colors)], linestyle='--', linewidth=2, alpha=0.7, label=label)
            plt.scatter(xs, ys, c=confs, cmap='Reds', s=30, alpha=0.7)
            pred_label_set[lane_idx] = pred_label_set[lane_idx] or (label is not None)
    if title:
        plt.title(title)
    plt.axis('off')
    # Only show legend if there are labeled artists
    handles, labels = plt.gca().get_legend_handles_labels()
    if any(labels):
        plt.legend(fontsize=8, loc='lower right')
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches='tight')
        plt.close()
    else:
        plt.show()
        plt.close()

# --- TRAINING PROGRESS PLOT ---
def create_training_progress_plot(csv_path, save_dir):
    """Create training progress plots (loss and learning rate only)"""
    if not os.path.exists(csv_path):
        return
    try:
        import pandas as pd
        df = pd.read_csv(csv_path)
        epochs = df['epoch']
        train_loss = df['train_loss']
        val_loss = df['val_loss']
        lr = df['learning_rate'] if 'learning_rate' in df.columns else None
        fig, ax1 = plt.subplots(figsize=(10, 6))
        ax1.plot(epochs, train_loss, label='Train Loss', color='blue')
        ax1.plot(epochs, val_loss, label='Val Loss', color='orange')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend(loc='upper left')
        if lr is not None:
            ax2 = ax1.twinx()
            ax2.plot(epochs, lr, label='Learning Rate', color='green', linestyle='--')
            ax2.set_ylabel('Learning Rate')
            ax2.legend(loc='upper right')
        plt.title('Training Progress')
        plt.tight_layout()
        plt.savefig(f"{save_dir}/training_progress.png", dpi=150, bbox_inches='tight')
        plt.close()
    except Exception as e:
        print(f"⚠️  Could not create progress plot: {e}")

# --- LOSS FUNCTIONS ---
# Simple focal loss
class FocalLoss(nn.Module):
    def __init__(self, gamma=2, weight=None, ignore_index=None):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.weight = weight
        # Default to -100 if None, as required by torch
        self.ignore_index = -100 if ignore_index is None else ignore_index

    def forward(self, inputs, targets):
        ce_loss = nn.functional.cross_entropy(inputs, targets, weight=self.weight, 
                                            ignore_index=self.ignore_index, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()

# Confidence-aware focal loss
class ConfidenceAwareFocalLoss(nn.Module):
    def __init__(self, gamma=2, weight=None, ignore_index=None, confidence_penalty=1.5):
        super(ConfidenceAwareFocalLoss, self).__init__()
        self.gamma = gamma
        self.weight = weight
        self.ignore_index = -100 if ignore_index is None else ignore_index
        self.confidence_penalty = confidence_penalty

    def forward(self, inputs, targets):
        ce_loss = nn.functional.cross_entropy(inputs, targets, weight=self.weight, 
                                            ignore_index=self.ignore_index, reduction='none')
        
        # Get probabilities after softmax
        probs = torch.softmax(inputs, dim=-1)
        max_probs = probs.max(dim=-1)[0]  # Get confidence

        # Penalize high confidence for wrong predictions
        pt = torch.exp(-ce_loss)
        # Higher confidence_penalty means more punishment for overconfidence
        focal_loss = (1 - pt) ** self.gamma * (1 + (max_probs * self.confidence_penalty * (1 - pt))) * ce_loss
        
        return focal_loss.mean()
    
# Label Smoothing Cross Entropy Loss
class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, smoothing=0.1, ignore_index=None, weight=None):
        super(LabelSmoothingCrossEntropy, self).__init__()
        self.smoothing = smoothing
        self.ignore_index = ignore_index
        self.weight = weight
        
    def forward(self, inputs, targets, mask=None):
        num_classes = inputs.size(-1)
        log_preds = nn.functional.log_softmax(inputs, dim=-1)
        
        # Create smoothed targets
        targets_smooth = torch.zeros_like(log_preds)
        targets_smooth.fill_(self.smoothing / (num_classes - 1))
        targets_smooth.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)
        
        loss = (-targets_smooth * log_preds)
        if self.weight is not None:
            # Apply class weights
            weight = self.weight.unsqueeze(0).expand_as(loss)
            loss = loss * weight
        
        loss = loss.sum(dim=-1)
        
        if mask is not None:
            loss = loss * mask.float()
            valid_elements = mask.sum()
            if valid_elements > 0:
                return loss.sum() / valid_elements
            else:
                return torch.tensor(0.0, device=loss.device, requires_grad=True)
        
        return loss.mean()

def analyze_dataset_balance(train_dataset, val_dataset):
    """Analysera data-balans för bättre förståelse"""
    print("\n📊 Dataset Analysis:")
    
    # Räkna lane existence
    train_lane_count = 0
    train_total_points = 0
    
    for i in range(min(100, len(train_dataset))):  # Sampla första 100
        _, lane_tensor, lane_exists = train_dataset[i]
        train_lane_count += lane_exists.sum().item()
        # Räkna faktiska lane punkter
        for lane_idx in range(NUM_LANES):
            points = (lane_tensor[lane_idx, :, 0] != -1).sum().item()
            train_total_points += points
    
    print(f"  Training:")
    print(f"    Lane existence rate: {train_lane_count / (100 * NUM_LANES):.2%}")
    print(f"    Avg points per lane: {train_total_points / train_lane_count:.1f}")
    
    # Samma för validation
    val_lane_count = 0
    val_total_points = 0
    
    for i in range(min(50, len(val_dataset))):
        _, lane_tensor, lane_exists = val_dataset[i]
        val_lane_count += lane_exists.sum().item()
        for lane_idx in range(NUM_LANES):
            points = (lane_tensor[lane_idx, :, 0] != -1).sum().item()
            val_total_points += points
    
    print(f"  Validation:")
    print(f"    Lane existence rate: {val_lane_count / (50 * NUM_LANES):.2%}")
    print(f"    Avg points per lane: {val_total_points / val_lane_count:.1f}")
    print()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', action='store_true', help='Resume training from latest checkpoint')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best_model.pth', help='Path to checkpoint file')
    args = parser.parse_args()

    print("🎯 Starting Lane Detection Training (no sky masking)")
    print("   ✅ Model now uses the entire image (no sky_threshold)")
    print("   ✅ Loss, metrics, and visualizations use all rows")
    print()

    # Gather data
    train_image_paths, train_label_paths = gather_image_label_pairs(train_dirs)
    val_image_paths, val_label_paths = gather_image_label_pairs(val_dirs)

    print(f"✅ Found {len(train_image_paths)} training images")
    print(f"✅ Found {len(val_image_paths)} validation images")

    if len(train_image_paths) == 0:
        print("❌ No training images found! Check your annotation directories.")
        return

    # Create datasets
    train_transform = get_train_transform()
    val_transform = get_val_transform()

    train_dataset = LaneDataset(train_image_paths, train_label_paths, transform=train_transform)
    val_dataset = LaneDataset(val_image_paths, val_label_paths, transform=val_transform)

    # Optimera data loading för snabbare träning
    num_workers = min(8, os.cpu_count())  # Anpassa till CPU cores
    print(f"🚀 Using {num_workers} workers for data loading")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, 
                            num_workers=num_workers, pin_memory=True, 
                            persistent_workers=True, prefetch_factor=2)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, 
                          num_workers=num_workers, pin_memory=True,
                          persistent_workers=True, prefetch_factor=2)

    # Analysera dataset balans
    analyze_dataset_balance(train_dataset, val_dataset)

    # Create model MED FÖRBÄTTRINGAR
    model = LaneModel(
        pretrained=True,
        backbone_name='resnet50'
    ).to(DEVICE)

    # Räkna parametrar för jämförelse
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"🏗️  Model: {total_params:,} total params, {trainable_params:,} trainable")
    print()

    # LOSS FUNCTIONS
    criterion_exist = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(2.0, device=DEVICE))

    # Optimizer with different learning rates for backbone and head
    # Backbone gets LR_BACKBONE, rest gets LEARNING_RATE
    backbone_params = list(model.backbone.parameters())
    head_params = [p for n, p in model.named_parameters() if not n.startswith('backbone.')]
    optimizer = optim.AdamW([
        {'params': backbone_params, 'lr': LR_BACKBONE},
        {'params': head_params, 'lr': LEARNING_RATE}
    ], weight_decay=WEIGHT_DECAY)

    # Setup logging
    os.makedirs("logs", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)

    csv_path = "logs/training_metrics.csv"
    start_epoch = 0
    best_val_miou = 0.0
    patience = PATIENCE
    patience_counter = 0
    best_loss = float('inf')

    # Resume logic
    if args.resume and os.path.exists(args.checkpoint):
        print(f"🔄 Resuming from checkpoint: {args.checkpoint}")
        checkpoint = torch.load(args.checkpoint, map_location=DEVICE)
        # Fallback: if checkpoint is just a state_dict, not a dict with keys
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            if 'optimizer_state_dict' in checkpoint:
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            if 'epoch' in checkpoint:
                start_epoch = checkpoint['epoch']
            if 'best_val_miou' in checkpoint:
                best_val_miou = checkpoint['best_val_miou']
            if 'train_loss' in checkpoint and 'val_loss' in checkpoint:
                best_loss = checkpoint['val_loss']
            print(f"   ➡️  Resumed at epoch {start_epoch}, best_val_miou={best_val_miou:.4f}, best_loss={best_loss:.4f}")
        else:
            # Assume checkpoint is just a model state_dict
            model.load_state_dict(checkpoint)
            print("   ➡️  Loaded model weights only (no optimizer/epoch info)")
    else:
        # If not resuming, create new csv
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            header = ["epoch", "train_loss", "val_loss", "learning_rate"]
            writer.writerow(header)

    # TensorBoard writer
    writer_tb = None
    if TENSORBOARD_AVAILABLE:
        writer_tb = SummaryWriter(log_dir="logs/lane_high_LR_training")

    # First, create the linear warmup scheduler
    scheduler_warmup = LambdaLR(optimizer, lr_lambda=linear_warmup_lambda)

    # Then, create the cosine annealing scheduler (starts after warmup)
    scheduler_cosine = CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS - WARMUP_EPOCHS, eta_min=5e-5)


    print("\n🚀 Starting training...")

    # --- Static class weights for CrossEntropyLoss (set manually) ---
    # Set a higher weight for all lane classes (indices 0 to GRIDDING_NUM-1), and a lower weight for the no-lane class (index GRIDDING_NUM)
    LANE_WEIGHT = 1.0      # Weight for all lane classes (0 to GRIDDING_NUM-1)
    NO_LANE_WEIGHT = 1.5   # Weight for the no-lane class (GRIDDING_NUM)
    class_weights = [LANE_WEIGHT] * GRIDDING_NUM + [NO_LANE_WEIGHT]
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32, device=DEVICE)

    # Training loop
    for epoch in range(start_epoch, NUM_EPOCHS):
        # === Freeze backbone for first 10 epochs ===
        if epoch < 5:
            for param in model.backbone.parameters():
                param.requires_grad = False
            if epoch == 0:
                print("🧊 Backbone frozen for first 5 epochs!")
                print(f"🚀 Learning rate HEAD set to {optimizer.param_groups[1]['lr']:.2e}")
        elif epoch == 5:
            for param in model.backbone.parameters():
                param.requires_grad = True
            optimizer.param_groups[0]['lr'] = LR_BACKBONE
            optimizer.param_groups[1]['lr'] = LEARNING_RATE
            print("🔥 Backbone unfrozen after 5 epochs!")
            print(f"🔄 Learning rate HEAD: {LEARNING_RATE:.2e}, BACKBONE: {LR_BACKBONE:.2e}")

        if 40 > epoch >= 30:
            # After 50 epochs, decrease LR for backbone
            optimizer.param_groups[0]['lr'] = LR_BACKBONE * 0.5
            print(f"🚀 LR Backbone decreased to {optimizer.param_groups[0]['lr']:.2e}")

        elif epoch >= 40:
            # After 80 epochs, decrease LR for backbone again
            optimizer.param_groups[0]['lr'] = LR_BACKBONE * 0.25
            print(f"🚀 LR Backbone decreased to {optimizer.param_groups[0]['lr']:.2e}")

        # Training phase
        model.train()
        train_loss = 0.0
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}")
        confidence_penalty = max(1.5 - epoch * 0.01, 0.5)
        ce_criterion = ConfidenceAwareFocalLoss(gamma=2, weight=class_weights_tensor, confidence_penalty=confidence_penalty)
        for batch_idx, (images, lane_tensor, lane_exists_target) in enumerate(progress_bar):
            images = images.to(DEVICE)
            lane_tensor = lane_tensor.to(DEVICE)
            lane_exists_target = lane_exists_target.to(DEVICE)

            # Create classification labels from row anchors
            if lane_tensor.dim() == 4:
                labels = create_lane_labels_from_row_anchors(lane_tensor)
            else:
                labels = create_lane_labels_from_row_anchors(lane_tensor.unsqueeze(0)).squeeze(0)
            labels = labels.to(DEVICE)

            pred_logits, lane_exists_pred = model(images)

            ce_loss = ce_criterion(
                pred_logits.permute(0,1,2,3).reshape(-1, GRIDDING_NUM+1),
                labels.reshape(-1)
            )

            loss_exist = criterion_exist(lane_exists_pred, lane_exists_target)
            loss = ce_loss + 0.2 * loss_exist

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            optimizer.step()

            train_loss += loss.item()
            progress_bar.set_postfix({'loss': f"{loss.item():.4f}"})

        num_batches = len(train_loader)
        train_loss /= num_batches
        # Compute no-lane precision, recall, F1 for training
        with torch.no_grad():
            pred_logits_flat = pred_logits.reshape(-1, GRIDDING_NUM+1)
            labels_flat = labels.reshape(-1)
            preds_flat = pred_logits_flat.argmax(dim=-1)
            # True no-lane: label == GRIDDING_NUM
            # Pred no-lane: pred == GRIDDING_NUM
            true_no_lane = (labels_flat == GRIDDING_NUM)
            pred_no_lane = (preds_flat == GRIDDING_NUM)
            tp = (true_no_lane & pred_no_lane).sum().item()
            fp = ((~true_no_lane) & pred_no_lane).sum().item()
            fn = (true_no_lane & (~pred_no_lane)).sum().item()
            if tp + fp > 0:
                no_lane_precision = tp / (tp + fp)
            else:
                no_lane_precision = float('nan')
            if tp + fn > 0:
                no_lane_recall = tp / (tp + fn)
            else:
                no_lane_recall = float('nan')
            if (no_lane_precision is not None and no_lane_recall is not None and
                (no_lane_precision + no_lane_recall) > 0):
                no_lane_f1 = 2 * no_lane_precision * no_lane_recall / (no_lane_precision + no_lane_recall)
            else:
                no_lane_f1 = float('nan')

        # Validation phase + metrics
        model.eval()
        val_loss = 0.0
        val_no_lane_loss = 0.0
        val_no_lane_count = 0
        val_no_lane_tp = 0
        val_no_lane_fp = 0
        val_no_lane_fn = 0
        all_pred_logits = []
        all_labels = []
        per_lane_losses_accum = None  # For accumulating per-lane losses
        per_lane_counts = None
        with torch.no_grad():
            confidence_penalty = max(1.5 - epoch * 0.01, 0.5)
            ce_criterion_val = ConfidenceAwareFocalLoss(gamma=2, weight=class_weights_tensor, confidence_penalty=confidence_penalty)
            for images, lane_tensor, lane_exists_target in val_loader:
                images = images.to(DEVICE)
                lane_tensor = lane_tensor.to(DEVICE)
                lane_exists_target = lane_exists_target.to(DEVICE)

                if lane_tensor.dim() == 4:
                    labels = create_lane_labels_from_row_anchors(lane_tensor)
                else:
                    labels = create_lane_labels_from_row_anchors(lane_tensor.unsqueeze(0)).squeeze(0)
                labels = labels.to(DEVICE)
                pred_logits, lane_exists_pred = model(images)

                ce_loss = ce_criterion_val(
                    pred_logits.permute(0,1,2,3).reshape(-1, GRIDDING_NUM+1),
                    labels.reshape(-1)
                )

                # Per-lane losses for reporting
                per_lane_losses = []
                for lane_idx in range(pred_logits.shape[1]):
                    lane_labels = labels[:, lane_idx, :].reshape(-1)
                    lane_logits = pred_logits[:, lane_idx, :, :].reshape(-1, GRIDDING_NUM+1)
                    valid_mask = (lane_labels != GRIDDING_NUM)
                    if valid_mask.any():
                        ce = ce_criterion_val(lane_logits[valid_mask], lane_labels[valid_mask])
                        per_lane_losses.append(ce.item())
                    else:
                        per_lane_losses.append(float('nan'))

                # Accumulate per-lane losses for reporting
                if per_lane_losses_accum is None:
                    per_lane_losses_accum = np.zeros(len(per_lane_losses))
                    per_lane_counts = np.zeros(len(per_lane_losses))
                for i, lane_loss in enumerate(per_lane_losses):
                    if not np.isnan(lane_loss):
                        per_lane_losses_accum[i] += lane_loss * images.size(0)
                        per_lane_counts[i] += images.size(0)

                # No-lane loss and F1 (validation)
                pred_logits_flat = pred_logits.reshape(-1, GRIDDING_NUM+1)
                labels_flat = labels.reshape(-1)
                preds_flat = pred_logits_flat.argmax(dim=-1)
                true_no_lane = (labels_flat == GRIDDING_NUM)
                pred_no_lane = (preds_flat == GRIDDING_NUM)
                tp = (true_no_lane & pred_no_lane).sum().item()
                fp = ((~true_no_lane) & pred_no_lane).sum().item()
                fn = (true_no_lane & (~pred_no_lane)).sum().item()
                val_no_lane_tp += tp
                val_no_lane_fp += fp
                val_no_lane_fn += fn
                no_lane_indices = (labels_flat == GRIDDING_NUM)
                if no_lane_indices.any():
                    no_lane_loss = ce_criterion_val(
                        pred_logits_flat[no_lane_indices],
                        labels_flat[no_lane_indices]
                    ).item()
                    val_no_lane_loss += no_lane_loss * no_lane_indices.sum().item()
                    val_no_lane_count += no_lane_indices.sum().item()
                else:
                    no_lane_loss = float('nan')
                loss_exist = criterion_exist(lane_exists_pred, lane_exists_target)
                loss = ce_loss + 0.2 * loss_exist
                val_loss += loss.item()
                all_pred_logits.append(pred_logits.cpu())
                all_labels.append(labels.cpu())
        num_val_batches = len(val_loader)
        val_loss /= num_val_batches
        if val_no_lane_count > 0:
            val_no_lane_loss /= val_no_lane_count
        else:
            val_no_lane_loss = float('nan')

        # Compute no-lane precision, recall, F1 for validation
        if (val_no_lane_tp + val_no_lane_fp) > 0:
            val_no_lane_precision = val_no_lane_tp / (val_no_lane_tp + val_no_lane_fp)
        else:
            val_no_lane_precision = float('nan')
        if (val_no_lane_tp + val_no_lane_fn) > 0:
            val_no_lane_recall = val_no_lane_tp / (val_no_lane_tp + val_no_lane_fn)
        else:
            val_no_lane_recall = float('nan')
        if (val_no_lane_precision is not None and val_no_lane_recall is not None and
            (val_no_lane_precision + val_no_lane_recall) > 0):
            val_no_lane_f1 = 2 * val_no_lane_precision * val_no_lane_recall / (val_no_lane_precision + val_no_lane_recall)
        else:
            val_no_lane_f1 = float('nan')

        # Compute average per-lane losses
        if per_lane_losses_accum is not None and per_lane_counts is not None:
            avg_per_lane_losses = per_lane_losses_accum / per_lane_counts
        else:
            avg_per_lane_losses = None

        # --- Compute metrics on all validation data ---
        all_pred_logits = torch.cat(all_pred_logits, dim=0)
        all_labels = torch.cat(all_labels, dim=0)
        metrics = compute_lane_metrics(all_pred_logits, all_labels, GRIDDING_NUM, tolerance=3)

        # --- Per-road-type metrics ---
        def extract_road_type(path):
            if "_motorväg100" in path:
                return "motorväg 100+"
            if "_motorväg70" in path:
                return "motorväg 70-90"
            if "_70" in path or "_60" in path:
                return "landsväg 60&70"
            if "_50" in path or "_40" in path:
                return "40&50 väg"
            if "_30" in path:
                return "30 bostadsområde"
            return "other"

        road_types = [extract_road_type(p) for p in val_image_paths]
        from collections import defaultdict
        road_type_indices = defaultdict(list)
        for idx, rt in enumerate(road_types):
            road_type_indices[rt].append(idx)

        # --- Update adaptive weights for next epoch ---
        print(f"\nEpoch {epoch+1}/{NUM_EPOCHS} - Validation Metrics:")
        print(f"  Learning Rate Head: {optimizer.param_groups[1]['lr']:.6f}")
        print(f"  Learning Rate Backbone: {optimizer.param_groups[0]['lr']:.6f}")
        print(f"  No-lane F1 (train): {no_lane_f1:.4f}")
        print(f"  No-lane F1 (val): {val_no_lane_f1:.4f}")
        print(f"  No-lane precision (val): {val_no_lane_precision:.4f}")
        print(f"  No-lane recall (val): {val_no_lane_recall:.4f}")
        print(f"  No-lane val loss: {val_no_lane_loss:.4f}")

        print("\n📊 Per-road-type validation metrics:")
        for rt, indices in road_type_indices.items():
            pred_logits_rt = all_pred_logits[indices]
            labels_rt = all_labels[indices]
            if len(indices) == 0:
                continue
            m_rt = compute_lane_metrics(pred_logits_rt, labels_rt, GRIDDING_NUM, tolerance=3)
            print(f"  {rt}: IoU={m_rt['relaxed_iou']:.4f}, Acc={m_rt['total_acc']:.4f}, F1={m_rt['f1']:.4f}, N={len(indices)}")
        # Print per-lane validation losses
        if avg_per_lane_losses is not None:
            for i, lane_loss in enumerate(avg_per_lane_losses):
                print(f"  Lane {i+1} val loss: {lane_loss:.4f}")
        print(f"  TP: {metrics['tp']}  FP: {metrics['fp']}  FN: {metrics['fn']}  TN: {metrics['tn']}")
        plot_confusion_counts(metrics['tp'], metrics['fp'], metrics['fn'], metrics['tn'], epoch+1, save_dir="visualizations")

        # --- Visualize confidence overlay for a few samples ---
        for i in range(2):
            idx = random.randint(0, all_pred_logits.shape[0]-1)
            pred_logits_sample = all_pred_logits[idx]
            gt_labels_sample = all_labels[idx]
            pred_grid = pred_logits_sample.argmax(dim=-1).numpy()
            pred_conf = torch.softmax(pred_logits_sample, dim=-1).max(dim=-1).values.numpy()
            image_path = val_image_paths[idx] if idx < len(val_image_paths) else None
            title = f"Val sample {idx}"
            save_path = f"visualizations/epoch_{epoch+1:03d}_val_conf_{i+1}.png"
            visualize_lanes_with_confidence(
                image_tensor=val_dataset[idx][0],
                gt_labels=gt_labels_sample.numpy(),
                pred_grid=pred_grid,
                pred_conf=pred_conf,
                row_anchors=ROW_ANCHORS,
                griding_num=GRIDDING_NUM,
                img_width=IMG_WIDTH,
                title=title,
                save_path=save_path
            )

        # Print epoch results
        print(f"  Train - Loss: {train_loss:.4f}")
        print(f"  Val   - Loss: {val_loss:.4f}\n")
        print(f"  Relaxed IoU: {metrics['relaxed_iou']:.4f}")
        print(f"  Total acc: {metrics['total_acc']:.4f}")
        print(f"  F1 score: {metrics['f1']:.4f}")


        # --- Scheduler step at end of epoch (after optimizer.step) ---
        if epoch < WARMUP_EPOCHS:
            scheduler_warmup.step()
        elif WARMUP_EPOCHS <= epoch < 15:
            pass  # Keep LR fixed at base LR
        else:
            scheduler_cosine.step()

        # Create training progress plot every 1 epochs
        if (epoch + 1) % 1 == 0:
            create_training_progress_plot(csv_path, "visualizations")
            print("  ✅ Training progress plot updated")

        # Log to CSV
        with open(csv_path, 'a', newline='') as f:
            writer = csv.writer(f)
            row = [epoch + 1, train_loss, val_loss, optimizer.param_groups[0]['lr']]
            writer.writerow(row)

        # Log to TensorBoard
        if writer_tb:
            writer_tb.add_scalar("Loss/Train", train_loss, epoch + 1)
            writer_tb.add_scalar("Loss/Val", val_loss, epoch + 1)
            writer_tb.add_scalar("LR", optimizer.param_groups[0]['lr'], epoch + 1)

        # --- Early stopping and best model logic based on relaxed IoU ---
        improved = False
        if metrics['relaxed_iou'] > best_val_miou + MIN_DELTA:
            best_val_miou = metrics['relaxed_iou']
            patience_counter = 0
            improved = True
            # Save best model
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_miou': best_val_miou,
                'val_loss': val_loss,
            }, args.checkpoint)
            print(f"✅ New best model saved! Relaxed IoU: {best_val_miou:.4f}")
        else:
            patience_counter += 1
            print(f"No improvement. Patience: {patience_counter}/{patience}")
        if patience_counter >= patience:
            print(f"⏹️ Early stopping triggered (no improvement in {patience} epochs)")
            break

    print(f"\n✅ Training completed! Best validation loss: {best_loss:.4f}")

    if writer_tb:
        writer_tb.close()

if __name__ == "__main__":
    main()
