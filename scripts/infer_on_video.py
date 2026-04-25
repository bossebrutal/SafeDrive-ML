import cv2
import torch
import numpy as np
from src.lane_model import LaneModel
from src.dataset_lane import IMG_HEIGHT, IMG_WIDTH, GRIDDING_NUM, NUM_LANES, NUM_ROW_ANCHORS, ROW_ANCHORS
import albumentations as A
from albumentations.pytorch import ToTensorV2

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SMOOTHING_ALPHA = 0.8  # Higher = smoother, but more lag
MIN_POINTS = 5

def get_val_transform():
    return A.Compose([
        A.Resize(IMG_HEIGHT, IMG_WIDTH),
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

def crop_and_resize(frame, out_w=IMG_WIDTH, out_h=IMG_HEIGHT):
    h, w = frame.shape[:2]
    top = int(h * 0.35)
    bottom = int(h * 0.95)
    cropped = frame[top:bottom, :]
    resized = cv2.resize(cropped, (out_w, out_h))
    return resized, top, bottom, h, w

def preprocess_frame(frame, transform):
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    transformed = transform(image=image)
    image_tensor = transformed["image"].unsqueeze(0).to(DEVICE)
    return image_tensor

def overlay_lanes_on_cropped(cropped_frame, pred_logits):
    pred_grid = pred_logits.argmax(dim=-1).cpu().numpy()[0]  # [NUM_LANES, NUM_ROW_ANCHORS]
    h, w = cropped_frame.shape[:2]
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
                cv2.circle(cropped_frame, (x, y), 5, (255, 0, 255), -1)
        
        # Filter out lane fragments with fewer points than MIN_POINTS
        if len(points) >= MIN_POINTS:
            cv2.polylines(cropped_frame, [np.array(points, np.int32)], isClosed=False, color=(0, 255, 0), thickness=2)
            lane_points.append(points)
        else:
            # Skip this lane if it doesn't meet the minimum points requirement
            lane_points.append([])

    return cropped_frame, lane_points

def map_points_to_original(points, crop_top, crop_bottom, orig_h, orig_w, crop_h, crop_w):
    mapped = []
    for (x, y) in points:
        x_orig = int(x * orig_w / crop_w)
        y_orig = int(y * (crop_bottom - crop_top) / crop_h + crop_top)
        mapped.append((x_orig, y_orig))
    return mapped

def overlay_lanes_on_original(frame, lane_points, crop_top, crop_bottom, orig_h, orig_w, crop_h, crop_w):
    for points in lane_points:
        mapped_points = map_points_to_original(points, crop_top, crop_bottom, orig_h, orig_w, crop_h, crop_w)
        for (x, y) in mapped_points:
            cv2.circle(frame, (x, y), 5, (255, 0, 255), -1)
        if len(mapped_points) > 1:
            cv2.polylines(frame, [np.array(mapped_points, np.int32)], isClosed=False, color=(0,255,0), thickness=2)
    return frame

def smooth_lane_points(prev_points, curr_points, alpha=SMOOTHING_ALPHA):
    if prev_points is None:
        return curr_points
    smoothed = []
    for prev_lane, curr_lane in zip(prev_points, curr_points):
        if len(prev_lane) != len(curr_lane):
            smoothed.append(curr_lane)
            continue
        lane = []
        for (x_prev, y_prev), (x_curr, y_curr) in zip(prev_lane, curr_lane):
            x = int(alpha * x_prev + (1 - alpha) * x_curr)
            y = int(alpha * y_prev + (1 - alpha) * y_curr)
            lane.append((x, y))
        smoothed.append(lane)
    return smoothed

def run_inference(model, frame, transform, lane_points_buffer=None):
    cropped_frame, crop_top, crop_bottom, orig_h, orig_w = crop_and_resize(frame)
    image_tensor = preprocess_frame(cropped_frame, transform)
    with torch.no_grad():
        pred_logits, _ = model(image_tensor)
    # Draw on cropped, then map to original
    _, lane_points = overlay_lanes_on_cropped(cropped_frame.copy(), pred_logits)
    # Smooth lane points
    smoothed_lane_points = smooth_lane_points(lane_points_buffer, lane_points)
    result_frame = overlay_lanes_on_original(frame.copy(), smoothed_lane_points, crop_top, crop_bottom, orig_h, orig_w, IMG_HEIGHT, IMG_WIDTH)
    return result_frame, smoothed_lane_points

def main(video_path, model_path, output_path):
    model = load_model(model_path)
    transform = get_val_transform()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Failed to open video: {video_path}")
        return

    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = cap.get(cv2.CAP_PROP_FPS)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    lane_points_buffer = None  # Initialize buffer

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        result_frame, lane_points_buffer = run_inference(model, frame, transform, lane_points_buffer)
        out.write(result_frame)

    cap.release()
    out.release()
    print(f"Saved output to {output_path}")

if __name__ == "__main__":
    import sys
    if len(sys.argv) != 4:
        print("Usage: python infer_on_video.py <video.mp4> <model.pth> <output.mp4>")
        sys.exit(1)
    main(sys.argv[1], sys.argv[2], sys.argv[3])