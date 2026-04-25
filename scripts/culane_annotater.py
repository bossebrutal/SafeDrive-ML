import torch
import cv2
import numpy as np
import os
import json
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt

# Anpassa till din modellarkitektur
from src.lane_model import LaneModel  # eller det namn du använder

# -------------------- Inställningar --------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "checkpoints/culanemodel/ep044.pth"
IMAGE_DIR = "test_images"  # din mapp med testbilder
IMG_HEIGHT, IMG_WIDTH = 288, 800
NUM_CLASSES = 201
ROW_ANCHORS = [...]  # exakt som i din träning
NUM_LANES = 4  # Anpassa till din modell (t.ex. 4 för CULane)

# -------------------- Modellsetup --------------------
model = LaneModel(pretrained=True) 
checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(checkpoint['model'] if 'model' in checkpoint else checkpoint)
model.to(DEVICE)
model.eval()

# -------------------- Preprocessing --------------------
transform = transforms.Compose([
    transforms.Resize((IMG_HEIGHT, IMG_WIDTH)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# -------------------- Inference --------------------
def run_inference_on_image(image_path):
    img = Image.open(image_path).convert("RGB")
    input_tensor = transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(input_tensor)

    # output shape: (B, num_lanes, num_row_anchors, num_classes)
    # For CULane, often output is (B, num_lanes, num_row_anchors, num_classes)
    if isinstance(output, (tuple, list)):
        output = output[0]
    if output.dim() == 4:
        # (B, num_lanes, num_row_anchors, num_classes)
        pred = output.argmax(dim=-1).squeeze(0).cpu().numpy()  # shape: (num_lanes, num_row_anchors)
    else:
        # fallback: (B, H, W)
        pred = output.argmax(dim=1).squeeze(0).cpu().numpy()
    return img, pred

# -------------------- Visualisering --------------------
def visualize_prediction(img, pred):
    img = np.array(img.resize((IMG_WIDTH, IMG_HEIGHT)))
    # If pred is (num_lanes, num_row_anchors), visualize as points
    if pred.ndim == 2:
        for lane_idx, lane in enumerate(pred):
            for y_idx, x in enumerate(lane):
                if x > 0 and x < IMG_WIDTH:
                    cv2.circle(img, (int(x), int(ROW_ANCHORS[y_idx])), 4, (0, 255 - lane_idx*60, lane_idx*60), -1)
        plt.figure(figsize=(12, 5))
        plt.imshow(img)
        plt.axis("off")
        plt.title("Lane Prediction Overlay (points)")
        plt.show()
    else:
        pred_color = (pred * (255 / pred.max())).astype(np.uint8)
        pred_color = cv2.applyColorMap(pred_color, cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(img, 0.6, pred_color, 0.4, 0)
        plt.figure(figsize=(12, 5))
        plt.imshow(overlay)
        plt.axis("off")
        plt.title("Lane Prediction Overlay")
        plt.show()

def save_prediction_as_json(image_path, pred, save_dir="auto_annotations"):
    """Save predicted lanes as annotation JSON (CULane style: list of lanes, each lane is list of [x, y])"""
    os.makedirs(save_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(image_path))[0]
    out_path = os.path.join(save_dir, base + ".json")
    lanes = []
    if pred.ndim == 2:
        for lane_idx, lane in enumerate(pred):
            points = []
            for y_idx, x in enumerate(lane):
                if x > 0 and x < IMG_WIDTH:
                    points.append([int(x), int(ROW_ANCHORS[y_idx])])
            if len(points) > 2:
                lanes.append(points)
    # Save as JSON: {"lanes": [[x1, y1], ...], ...}
    with open(out_path, "w") as f:
        json.dump({"lanes": lanes}, f, indent=2)
    print(f"✅ Saved annotation: {out_path}")

# -------------------- Kör test --------------------
for fname in os.listdir(IMAGE_DIR):
    if fname.endswith((".jpg", ".png")):
        img_path = os.path.join(IMAGE_DIR, fname)
        img, pred = run_inference_on_image(img_path)
        visualize_prediction(img, pred)
        save_prediction_as_json(img_path, pred)
