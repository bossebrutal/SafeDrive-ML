import os
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Optional Albumentations detection
try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    _ALBU_OK = True
except ImportError:
    from torchvision import transforms
    _ALBU_OK = False

def get_train_transform(img_h, img_w):
    if _ALBU_OK:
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
            A.Affine(scale=(0.95, 1.05), translate_percent=(-0.05, 0.05), rotate=(-2, 2), shear=(-2, 2), p=0.4),
            A.Perspective(scale=(0.02, 0.05), p=0.3),
            A.RandomRain(rain_type='drizzle', brightness_coefficient=0.2, drop_width=1, drop_length=10, p=0.5),
            A.RandomShadow(shadow_roi=(0, 0.5, 1, 1), num_shadows_limit=(1, 2), shadow_dimension=5, p=0.4),
            A.CLAHE(clip_limit=2.0, tile_grid_size=(8,8), p=0.4),
            A.GridDistortion(num_steps=5, distort_limit=0.3, p=0.4),
            A.CoarseDropout(num_holes_range=(8, 8), hole_height_range=(8, 8), hole_width_range=(16, 16), p=0.4),
            A.Resize(img_h, img_w),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])
    else:
        from torchvision import transforms
        return transforms.Compose([
            transforms.Resize((img_h, img_w)),
            transforms.RandomHorizontalFlip(p=0.15),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05),
            transforms.RandomRotation(degrees=2),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

def get_val_transform(img_h, img_w):
    if _ALBU_OK:
        return A.Compose([
            A.Resize(img_h, img_w),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])
    else:
        from torchvision import transforms
        return transforms.Compose([
            transforms.Resize((img_h, img_w)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

def compute_lane_metrics(pred_logits, labels, griding_num, tolerance=3):
    B, N, A, C = pred_logits.shape
    probs = torch.softmax(pred_logits, dim=-1)
    pred_grid = pred_logits.argmax(dim=-1)
    gt_grid = labels
    pred_conf = probs.gather(-1, pred_grid.unsqueeze(-1)).squeeze(-1)
    valid_mask = (gt_grid != griding_num)
    pred_lane_mask = (pred_grid != griding_num)
    relaxed_correct = (pred_lane_mask & valid_mask & (torch.abs(pred_grid - gt_grid) <= tolerance))
    per_lane_acc, per_lane_relaxed_iou = [], []
    tp = fp = fn = tn = 0
    for lane in range(N):
        lane_valid = valid_mask[:, lane, :]
        lane_pred = pred_lane_mask[:, lane, :]
        lane_relaxed = relaxed_correct[:, lane, :]
        n_gt = lane_valid.sum().item()
        n_correct = lane_relaxed.sum().item()
        acc = n_correct / n_gt if n_gt > 0 else 0.0
        per_lane_acc.append(acc)
        union = (lane_valid | lane_pred).sum().item()
        intersection = lane_relaxed.sum().item()
        iou = intersection / union if union > 0 else 0.0
        per_lane_relaxed_iou.append(iou)
        tp += ((lane_pred & lane_valid & (torch.abs(pred_grid[:, lane, :] - gt_grid[:, lane, :]) <= tolerance)).sum().item())
        fp += ((lane_pred & ~lane_valid).sum().item())
        fn += ((~lane_pred & lane_valid).sum().item())
        tn += ((~lane_pred & ~lane_valid).sum().item())
    total_acc = sum([relaxed_correct[:, lane, :].sum().item() for lane in range(N)]) / (valid_mask.sum().item() + 1e-8)
    relaxed_iou = sum(per_lane_relaxed_iou) / N
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8) if (precision + recall) > 0 else 0.0
    return {
        'relaxed_iou': relaxed_iou,
        'per_lane_acc': per_lane_acc,
        'total_acc': total_acc,
        'f1': f1,
        'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
        'confidences': pred_conf.detach().cpu().numpy(),
    }

def plot_confusion_counts(tp, fp, fn, tn, epoch, save_dir="visualizations"):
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

def visualize_lanes_with_confidence(image_tensor, gt_labels, pred_grid, pred_conf, row_anchors, griding_num, img_width, colors=None, title=None, save_path=None):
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
    gt_label_set = False
    for lane_idx in range(num_lanes):
        xs, ys = [], []
        for anchor_idx in range(anchor_range):
            anchor_y = row_anchors[anchor_idx]
            x_grid = gt_labels[lane_idx, anchor_idx]
            if x_grid != -1 and x_grid != griding_num:
                x = int(round(x_grid * img_width / griding_num))
                xs.append(x); ys.append(anchor_y)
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
    pred_label_set = [False] * num_lanes
    for lane_idx in range(num_lanes):
        xs, ys, confs = [], [], []
        for anchor_idx in range(anchor_range):
            anchor_y = row_anchors[anchor_idx]
            x_grid = pred_grid[lane_idx, anchor_idx]
            conf = pred_conf[lane_idx, anchor_idx]
            if x_grid != griding_num:
                x = int(round(x_grid * img_width / griding_num))
                xs.append(x); ys.append(anchor_y); confs.append(conf)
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
    if any(plt.gca().get_legend_handles_labels()[1]):
        plt.legend(fontsize=8, loc='lower right')
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches='tight'); plt.close()
    else:
        plt.show(); plt.close()

def create_training_progress_plot(csv_path, save_dir):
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
        os.makedirs(save_dir, exist_ok=True)
        plt.savefig(f"{save_dir}/training_progress.png", dpi=150, bbox_inches='tight')
        plt.close()
    except Exception as e:
        print(f"⚠️  Could not create progress plot: {e}")

def analyze_dataset_balance(train_dataset, val_dataset, num_lanes: int):
    print("\n📊 Dataset Analysis:")
    train_lane_count = 0; train_total_points = 0
    for i in range(min(100, len(train_dataset))):
        _, lane_tensor, lane_exists = train_dataset[i]
        train_lane_count += lane_exists.sum().item()
        for lane_idx in range(num_lanes):
            points = (lane_tensor[lane_idx, :, 0] != -1).sum().item()
            train_total_points += points
    if train_lane_count > 0:
        print(f"  Training:")
        print(f"    Lane existence rate: {train_lane_count / (100 * num_lanes):.2%}")
        print(f"    Avg points per lane: {train_total_points / train_lane_count:.1f}")

    val_lane_count = 0; val_total_points = 0
    for i in range(min(50, len(val_dataset))):
        _, lane_tensor, lane_exists = val_dataset[i]
        val_lane_count += lane_exists.sum().item()
        for lane_idx in range(num_lanes):
            points = (lane_tensor[lane_idx, :, 0] != -1).sum().item()
            val_total_points += points
    if val_lane_count > 0:
        print(f"  Validation:")
        print(f"    Lane existence rate: {val_lane_count / (50 * num_lanes):.2%}")
        print(f"    Avg points per lane: {val_total_points / val_lane_count:.1f}")
    print()