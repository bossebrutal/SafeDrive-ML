import os
import json
import torch
import numpy as np
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2


# --- ROW ANCHORS & GRIDDING (classic approach) ---
# Use row anchors and griding_num for lane classification

# --- Konstanter ---

# --- Lane anchor/grid constants ---
GRIDDING_NUM = 200
IMG_WIDTH = 800
IMG_HEIGHT = 288
NUM_LANES = 4
original_w = 1640
original_h = 590

# --- Non-uniform row anchors: denser at bottom, sparser at top ---

# --- Improved: Non-uniform row anchors, bottom (car) to about 60% up, denser at bottom ---
NUM_ROW_ANCHORS = 20
def generate_nonuniform_row_anchors(num_anchors=NUM_ROW_ANCHORS, y_start=None, y_end=None):
    """
    Generate row anchors from bottom (car) up to about 60% of the image, denser at the bottom.
    Uses a reversed quadratic distribution for anchor placement.
    """
    if y_start is None:
        y_start = IMG_HEIGHT - 1  # bottom of image
    if y_end is None:
        y_end = int(IMG_HEIGHT * 0.40)  # about 40% up the image
    anchors = []
    for i in range(num_anchors):
        t = i / (num_anchors - 1)
        # Reversed quadratic: more anchors near bottom (y_start)
        y = int(round(y_start - (y_start - y_end) * (t ** 1.0)))
        anchors.append(y)
    anchors[-1] = y_end  # Ensure last anchor is exactly y_end
    return anchors

ROW_ANCHORS = generate_nonuniform_row_anchors()


# --- ROW-ANCHOR INTERPOLATION & LABEL GENERATION ---
def interpolate_lane_points(points, row_anchors):
    """
    Interpolate x for each row anchor given (x, y) points for a lane.
    Returns (anchor_y, x_interp) or (-1, -1) if interpolation not possible.
    """
    if len(points) < 2:
        return [(-1, -1)] * len(row_anchors)
    points = sorted(points, key=lambda p: p[1])  # sort by y (ascending)
    xs, ys = zip(*points)
    xs = np.array(xs)
    ys = np.array(ys)
    interp_xs = np.interp(row_anchors, ys, xs, left=np.nan, right=np.nan)
    result = []
    for anchor_y, x in zip(row_anchors, interp_xs):
        # Only valid if anchor_y is within the annotation y-range
        if anchor_y < min(ys) or anchor_y > max(ys) or np.isnan(x):
            result.append((-1, -1))
        else:
            result.append((anchor_y, int(round(x))))
    return result


class LaneDataset(Dataset):
    def __init__(self, image_paths, label_paths, transform=None):
        self.image_paths = image_paths
        self.label_paths = label_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert("RGB")
        with open(self.label_paths[idx], 'r') as f:
            data = json.load(f)

        all_points = []
        for shape in data.get("shapes", []):
            points = [
                (
                    float(p[0]) * IMG_WIDTH / original_w,
                    float(p[1]) * IMG_HEIGHT / original_h
                )
                for p in shape["points"]
            ]
            all_points.append(points)

        # Pad to NUM_LANES
        while len(all_points) < NUM_LANES:
            all_points.append([])
        all_points = all_points[:NUM_LANES]

        # Interpolate for each lane at each row anchor
        lane_tensor = np.full((NUM_LANES, NUM_ROW_ANCHORS, 2), -1, dtype=np.int32)
        for lane_idx, lane_points in enumerate(all_points):
            interp_points = interpolate_lane_points(lane_points, ROW_ANCHORS)
            for anchor_idx, (anchor_y, x) in enumerate(interp_points):
                if anchor_y == -1 or x < 0 or x >= IMG_WIDTH:
                    continue
                # Use round for better alignment
                grid_x = int(round(x * GRIDDING_NUM / IMG_WIDTH))
                grid_x = max(0, min(grid_x, GRIDDING_NUM - 1))
                lane_tensor[lane_idx, anchor_idx, 0] = anchor_y
                lane_tensor[lane_idx, anchor_idx, 1] = grid_x


        if isinstance(self.transform, A.BasicTransform) or isinstance(self.transform, A.Compose):
            image_np = np.array(image)
            transformed = self.transform(image=image_np)
            image_tensor = transformed["image"]
        else:
            image_tensor = self.transform(image) if self.transform else transforms.ToTensor()(image)

        # Lane existence
        lane_exist = [len(lane_points) > 0 for lane_points in all_points]
        lane_exist_tensor = torch.tensor(lane_exist, dtype=torch.float32)

        lane_tensor = torch.from_numpy(lane_tensor)

        return image_tensor, lane_tensor, lane_exist_tensor

def create_lane_labels_from_row_anchors(lane_tensor, griding_num=GRIDDING_NUM, num_row_anchors=NUM_ROW_ANCHORS):
    """
    Create per-row-anchor lane labels for classification, as in the attached diagram.
    For each lane and row anchor, output the grid cell index (0..griding_num-1), or griding_num if no lane in this row.
    Args:
        lane_tensor: [B, NUM_LANES, NUM_ROW_ANCHORS, 2] (y, x_grid)
        griding_num: number of grid cells
        num_row_anchors: number of row anchors
    Returns:
        labels: [B, NUM_LANES, NUM_ROW_ANCHORS] (int64)
    """
    batch_size, num_lanes, num_row_anchors, _ = lane_tensor.shape
    labels = torch.full((batch_size, num_lanes, num_row_anchors), griding_num, dtype=torch.long)
    for b in range(batch_size):
        for lane_idx in range(num_lanes):
            for anchor_idx in range(num_row_anchors):
                anchor_y, x_grid = lane_tensor[b, lane_idx, anchor_idx]
                if anchor_y.item() == -1 or x_grid.item() == -1:
                    continue
                labels[b, lane_idx, anchor_idx] = x_grid.item()
    return labels


