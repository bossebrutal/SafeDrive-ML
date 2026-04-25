import os
import numpy as np
from PIL import Image

# 1. Definiera dina labels och färger
labels = [
    "lane_middle_left_exit_marked",
    "lane_middle_right_exit_marked",
    "lane_left_edge",
    "lane_divider",
    "lane_left_divider",
    "lane_left_divider_marked",
    "lane_left_solid_marked",
    "lane_left_middle",
    "lane_middle",
    "lane_left_roundabout",
    "lane_right_roundabout",
    "lane_middle_right_roundabout",
    "lane_middle_left_roundabout",
    "lane_right_busstop",
    "lane_left_edge_solid_marked",
    "lane_middle_right_marked",
    "lane_middle_right_solid_marked"
]
label_to_id = {label: idx+1 for idx, label in enumerate(labels)}  # 0 reserverad för bakgrund

# Exempel på färg per label (RGB)
label_colors = {
    label: (int(255 * (i / len(labels))), int(255 * ((len(labels)-i) / len(labels))), int(128 + 64 * (i % 2)))
    for i, label in enumerate(labels)
}
label_colors["background"] = (0, 0, 0)

# 2. Funktion för att konvertera en mask från färg till klass-ID
def mask_from_labelme(mask_img, label_map):
    mask = np.array(mask_img)
    class_mask = np.zeros(mask.shape[:2], dtype=np.uint8)
    for label, class_id in label_map.items():
        # Hitta färgen för denna label
        color = label_colors[label] if label in label_colors else (0, 0, 0)
        # Skapa en mask för denna färg
        match = np.all(mask == color, axis=-1)
        class_mask[match] = class_id
    return class_mask

# 3. Ange vilka mappar som ska konverteras
input_dirs = [
    "../annotations/train/20180625_30bostadsområde_59.11937_18.10778_59",
    "../annotations/train/20180625_30gulf_59.10603_18.04176_69",
    "../annotations/train/20180625_30rödljus_59.12324_18.10953_60",
    "../annotations/train/20180625_motorväg1_59.19478_18.13729_04",
    "../annotations/train/20180625_motorväg_arbete_59.18077_18.15450_05",
    "../annotations/val/20180625_30bostadsområde_59.11937_18.10778_59",
    "../annotations/val/20180625_30gulf_59.10603_18.04176_69",
    "../annotations/val/20180625_motorväg_arbete2_59.16804_18.15900_06",
    "../annotations/val/20180625_motorväg1_59.19478_18.13729_04",
]
output_base = "../dataset/masks"

os.makedirs(output_base, exist_ok=True)

for split in ["train", "val"]:
    input_base = f"../annotations/{split}"
    output_dir = os.path.join(output_base, split)
    os.makedirs(output_dir, exist_ok=True)
    for video in os.listdir(input_base):
        video_in = os.path.join(input_base, video)
        video_out = os.path.join(output_dir, video)
        os.makedirs(video_out, exist_ok=True)
        for fname in os.listdir(video_in):
            if not fname.endswith(".png"):
                continue
            mask_path = os.path.join(video_in, fname)
            mask_img = Image.open(mask_path).convert("RGB")
            class_mask = mask_from_labelme(mask_img, label_to_id)
            out_path = os.path.join(video_out, fname)
            Image.fromarray(class_mask).save(out_path)
        print(f"✅ Konverterat {video} i {split}")

print("✅ Alla maskbilder konverterade till klass-ID:n!")