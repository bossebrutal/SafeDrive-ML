import os
import csv
import math
import random
from collections import defaultdict

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

# Project modules
from src.dataset_lane import (
    LaneDataset, create_lane_labels_from_row_anchors,
    GRIDDING_NUM, NUM_LANES, IMG_HEIGHT, IMG_WIDTH, ROW_ANCHORS
)
from src.lane_model import LaneModel
from src.training_utils import (
    get_train_transform, get_val_transform, compute_lane_metrics,
    plot_confusion_counts, visualize_lanes_with_confidence,
    create_training_progress_plot, analyze_dataset_balance
)
from src.losses import ConfidenceAwareFocalLoss
from src.data_paths import train_dirs, val_dirs, gather_image_label_pairs  # <-- import paths + helper

# Optional TensorBoard
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except Exception:
    TENSORBOARD_AVAILABLE = False


# --- CONFIG ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
NUM_EPOCHS = 60
BATCH_SIZE = 6
LEARNING_RATE = 5e-4
LR_BACKBONE = 4e-5
WEIGHT_DECAY = 1e-2
GRAD_CLIP_NORM = 0.5
PATIENCE = 15
MIN_DELTA = 2e-4

# Static class weights for CrossEntropyLoss
LANE_WEIGHT = 1.0
NO_LANE_WEIGHT = 1.5


def set_seeds(seed=SEED):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main(resume=False, checkpoint="checkpoints/best_model.pth"):
    set_seeds()

    os.makedirs("logs", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("visualizations", exist_ok=True)

    train_images, train_labels = gather_image_label_pairs(train_dirs)
    val_images, val_labels = gather_image_label_pairs(val_dirs)
    print(f"✅ Found {len(train_images)} training images")
    print(f"✅ Found {len(val_images)} validation images")
    if len(train_images) == 0:
        print("❌ No training images found.")
        return

    train_transform = get_train_transform(IMG_HEIGHT, IMG_WIDTH)
    val_transform = get_val_transform(IMG_HEIGHT, IMG_WIDTH)

    train_dataset = LaneDataset(train_images, train_labels, transform=train_transform)
    val_dataset = LaneDataset(val_images, val_labels, transform=val_transform)

    num_workers = min(8, os.cpu_count() or 0)
    print(f"🚀 Using {num_workers} workers for data loading")

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=num_workers, pin_memory=True,
        persistent_workers=True, prefetch_factor=2
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=num_workers, pin_memory=True,
        persistent_workers=True, prefetch_factor=2
    )

    analyze_dataset_balance(train_dataset, val_dataset, NUM_LANES)

    model = LaneModel(pretrained=True, backbone_name='resnet50').to(DEVICE)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"🏗️  Model: {total_params:,} total params, {trainable_params:,} trainable")

    # Losses
    class_weights = [LANE_WEIGHT] * GRIDDING_NUM + [NO_LANE_WEIGHT]
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32, device=DEVICE)
    criterion_cls = ConfidenceAwareFocalLoss(gamma=2, weight=class_weights_tensor, confidence_penalty=1.5)
    criterion_exist = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(2.0, device=DEVICE))

    # Optimizer (different LR for backbone/head)
    backbone_params = list(model.backbone.parameters())
    head_params = [p for n, p in model.named_parameters() if not n.startswith('backbone.')]
    optimizer = optim.AdamW(
        [{'params': backbone_params, 'lr': LR_BACKBONE},
         {'params': head_params, 'lr': LEARNING_RATE}],
        weight_decay=WEIGHT_DECAY
    )

    # Logging
    csv_path = "logs/training_metrics.csv"
    if not resume:
        with open(csv_path, 'w', newline='') as f:
            csv.writer(f).writerow(["epoch", "train_loss", "val_loss", "learning_rate"])
    writer_tb = SummaryWriter(log_dir="logs/lane_high_LR_training") if TENSORBOARD_AVAILABLE else None

    start_epoch = 0
    best_val_miou = 0.0
    patience_counter = 0

    # Resume
    if resume and os.path.exists(checkpoint):
        print(f"🔄 Resuming from checkpoint: {checkpoint}")
        ckpt = torch.load(checkpoint, map_location=DEVICE)
        if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
            model.load_state_dict(ckpt['model_state_dict'])
            if 'optimizer_state_dict' in ckpt:
                optimizer.load_state_dict(ckpt['optimizer_state_dict'])
            start_epoch = ckpt.get('epoch', 0)
            best_val_miou = ckpt.get('best_val_miou', 0.0)
            print(f"   ➡️  Resumed at epoch {start_epoch}, best_val_miou={best_val_miou:.4f}")
        else:
            model.load_state_dict(ckpt)
            print("   ➡️  Loaded model weights only (no optimizer/epoch info)")

    print("\n🚀 Starting training...")
    for epoch in range(start_epoch, NUM_EPOCHS):
        # Freeze backbone first 5 epochs
        if epoch < 5:
            for p in model.backbone.parameters():
                p.requires_grad = False
            if epoch == 0:
                print("🧊 Backbone frozen for first 5 epochs")
        elif epoch == 5:
            for p in model.backbone.parameters():
                p.requires_grad = True
            print("🔥 Backbone unfrozen")

        # Optional manual LR nudges
        if 30 <= epoch < 40:
            optimizer.param_groups[0]['lr'] = LR_BACKBONE * 0.5
        elif epoch >= 40:
            optimizer.param_groups[0]['lr'] = LR_BACKBONE * 0.25

        # Train
        model.train()
        train_loss = 0.0
        progress = tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}")
        confidence_penalty = max(1.5 - epoch * 0.01, 0.5)
        criterion_cls.confidence_penalty = confidence_penalty

        for images, lane_tensor, lane_exists_target in progress:
            images = images.to(DEVICE)
            lane_tensor = lane_tensor.to(DEVICE)
            lane_exists_target = lane_exists_target.to(DEVICE)

            labels = create_lane_labels_from_row_anchors(lane_tensor) if lane_tensor.dim() == 4 \
                else create_lane_labels_from_row_anchors(lane_tensor.unsqueeze(0)).squeeze(0)
            labels = labels.to(DEVICE)

            pred_logits, lane_exists_pred = model(images)
            ce_loss = criterion_cls(
                pred_logits.permute(0,1,2,3).reshape(-1, GRIDDING_NUM+1),
                labels.reshape(-1)
            )
            loss_exist = criterion_exist(lane_exists_pred, lane_exists_target)
            loss = ce_loss + 0.2 * loss_exist

        
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            optimizer.step()
            optimizer.zero_grad()

            train_loss += loss.item()
            progress.set_postfix({'loss': f"{loss.item():.4f}"})

        train_loss /= max(1, len(train_loader))

        # Validate
        model.eval()
        val_loss = 0.0
        all_pred_logits, all_labels = [], []
        with torch.no_grad():
            for images, lane_tensor, lane_exists_target in val_loader:
                images = images.to(DEVICE)
                lane_tensor = lane_tensor.to(DEVICE)
                lane_exists_target = lane_exists_target.to(DEVICE)

                labels = create_lane_labels_from_row_anchors(lane_tensor) if lane_tensor.dim() == 4 \
                    else create_lane_labels_from_row_anchors(lane_tensor.unsqueeze(0)).squeeze(0)
                labels = labels.to(DEVICE)

                pred_logits, lane_exists_pred = model(images)
                ce_loss = criterion_cls(
                    pred_logits.permute(0,1,2,3).reshape(-1, GRIDDING_NUM+1),
                    labels.reshape(-1)
                )
                loss_exist = criterion_exist(lane_exists_pred, lane_exists_target)
                loss = ce_loss + 0.2 * loss_exist

                val_loss += loss.item()
                all_pred_logits.append(pred_logits.cpu())
                all_labels.append(labels.cpu())

        val_loss /= max(1, len(val_loader))
        all_pred_logits = torch.cat(all_pred_logits, dim=0)
        all_labels = torch.cat(all_labels, dim=0)
        metrics = compute_lane_metrics(all_pred_logits, all_labels, GRIDDING_NUM, tolerance=3)

        # Log
        with open(csv_path, 'a', newline='') as f:
            csv.writer(f).writerow([epoch + 1, train_loss, val_loss, optimizer.param_groups[0]['lr']])
        if writer_tb:
            writer_tb.add_scalar("Loss/Train", train_loss, epoch + 1)
            writer_tb.add_scalar("Loss/Val", val_loss, epoch + 1)
            writer_tb.add_scalar("LR", optimizer.param_groups[0]['lr'], epoch + 1)

        print(f"  Train - Loss: {train_loss:.4f}")
        print(f"  Val   - Loss: {val_loss:.4f}")
        print(f"  Relaxed IoU: {metrics['relaxed_iou']:.4f}  Acc: {metrics['total_acc']:.4f}  F1: {metrics['f1']:.4f}")

        # Save best
        improved = metrics['relaxed_iou'] > best_val_miou + MIN_DELTA
        if improved:
            best_val_miou = metrics['relaxed_iou']
            patience_counter = 0
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_miou': best_val_miou,
                'val_loss': val_loss,
            }, checkpoint)
            print(f"✅ New best model saved! Relaxed IoU: {best_val_miou:.4f}")
        else:
            patience_counter += 1
            print(f"No improvement. Patience: {patience_counter}/{PATIENCE}")
            if patience_counter >= PATIENCE:
                print(f"⏹️ Early stopping (no improvement in {PATIENCE} epochs)")
                break

        # Plots
        plot_confusion_counts(metrics['tp'], metrics['fp'], metrics['fn'], metrics['tn'], epoch+1, save_dir="visualizations")
        create_training_progress_plot(csv_path, "visualizations")

        # Safe visualization sampling
        if len(val_dataset) > 0:
            viz_idx = random.randrange(min(len(val_dataset), all_pred_logits.shape[0]))
            pred_logits_sample = all_pred_logits[viz_idx]
            gt_labels_sample = all_labels[viz_idx]
            pred_grid = pred_logits_sample.argmax(dim=-1).numpy()
            pred_conf = torch.softmax(pred_logits_sample, dim=-1).max(dim=-1).values.numpy()
            visualize_lanes_with_confidence(
                image_tensor=val_dataset[viz_idx][0],
                gt_labels=gt_labels_sample.numpy(),
                pred_grid=pred_grid,
                pred_conf=pred_conf,
                row_anchors=ROW_ANCHORS,
                griding_num=GRIDDING_NUM,
                img_width=IMG_WIDTH,
                title=f"Val sample {viz_idx}",
                save_path=f"visualizations/epoch_{epoch+1:03d}_val_conf.png"
            )

    if writer_tb:
        writer_tb.close()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best_model.pth')
    args = parser.parse_args()
    main(resume=args.resume, checkpoint=args.checkpoint)