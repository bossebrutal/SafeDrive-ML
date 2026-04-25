import sys
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import os

from src.dataset_lane import ROW_ANCHORS, IMG_HEIGHT, original_h
# Import row anchor logic from dataset_lane.py
scaled_anchors = [int(y * (original_h / IMG_HEIGHT)) for y in ROW_ANCHORS]

def visualize_row_anchors_on_image(image_path, scaled_anchors, save_path=None):
    """
    Visualize the row anchors as horizontal lines on a sample image.
    """
    img = Image.open(image_path).convert("RGB")
    img_np = np.array(img)
    plt.figure(figsize=(10, 6))
    plt.imshow(img_np)
    for y in scaled_anchors:
        plt.axhline(y, color='red', linestyle='--', linewidth=1)
    plt.title(f"Row Anchors ({len(scaled_anchors)})")
    plt.axis('off')
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches='tight')
        plt.close()
        print(f"Saved visualization to {save_path}")
    else:
        plt.show()
        plt.close()

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python visualize_row_anchors.py <image_path> [output_path]")
        sys.exit(1)
    image_path = sys.argv[1]
    save_path = sys.argv[2] if len(sys.argv) > 2 else None
    if not os.path.exists(image_path):
        print(f"Image not found: {image_path}")
        sys.exit(1)
    visualize_row_anchors_on_image(image_path, scaled_anchors, save_path)
