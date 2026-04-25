import cv2
import torch
import numpy as np
from src.lane_model import LaneModel
from src.dataset_lane import IMG_HEIGHT, IMG_WIDTH, GRIDDING_NUM, NUM_LANES, NUM_ROW_ANCHORS, ROW_ANCHORS
import albumentations as A
from albumentations.pytorch import ToTensorV2

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_val_transform():
    return A.Compose([
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

def load_model(model_path):
    model = LaneModel(pretrained=False, backbone_name='resnet50').to(DEVICE)
    checkpoint = torch.load(model_path, map_location=DEVICE)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    model.eval()
    return model

def preprocess_frame(frame, transform):
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    transformed = transform(image=image)
    image_tensor = transformed["image"].unsqueeze(0).to(DEVICE)
    return image_tensor


def smooth_lane_points(points, window_size=3):
    """Smooths a list of (x, y) points using a moving average."""
    points = np.array(points)
    if len(points) < window_size:
        return points.tolist()
    smoothed = np.copy(points)
    for i in range(1, len(points)-1):
        smoothed[i] = np.mean(points[i-1:i+2], axis=0)
    return smoothed.tolist()

def overlay_lanes_on_image(frame, pred_logits):
    pred_grid = pred_logits.argmax(dim=-1).cpu().numpy()[0]
    h, w = frame.shape[:2]
    lane_points = []
    for lane_idx in range(NUM_LANES):
        points = []
        for anchor_idx in range(NUM_ROW_ANCHORS):
            x_grid = pred_grid[lane_idx, anchor_idx]
            if x_grid != GRIDDING_NUM:
                x_model = x_grid * IMG_WIDTH / GRIDDING_NUM
                x = int(round(x_model * w / IMG_WIDTH))
                y_model = ROW_ANCHORS[anchor_idx]
                y = int(round(y_model * h / IMG_HEIGHT))
                points.append((x, y))
        # Smooth the points before drawing
        if len(points) > 1:
            points = smooth_lane_points(points, window_size=3)
            for (x, y) in points:
                cv2.circle(frame, (int(x), int(y)), 5, (255, 0, 255), -1)
            cv2.polylines(frame, [np.array(points, np.int32)], isClosed=False, color=(0,255,0), thickness=2)
        lane_points.append(points)
    return frame

def run_inference(model, frame, transform):
    image_tensor = preprocess_frame(frame, transform)
    with torch.no_grad():
        pred_logits, _ = model(image_tensor)
    result_frame = overlay_lanes_on_image(frame.copy(), pred_logits)
    return result_frame

def main(image_path, model_path, output_path):
    model = load_model(model_path)
    transform = get_val_transform()

    frame = cv2.imread(image_path)
    if frame is None:
        print(f"Failed to read image: {image_path}")
        return

    result_frame = run_inference(model, frame, transform)
    cv2.imwrite(output_path, result_frame)
    print(f"Saved output to {output_path}")

if __name__ == "__main__":
    import sys
    if len(sys.argv) != 4:
        print("Usage: python infer_on_single_png.py <input.png> <model.pth> <output.png>")
        sys.exit(1)
    main(sys.argv[1], sys.argv[2], sys.argv[3])