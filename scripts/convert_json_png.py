import os
import json
import numpy as np
import cv2

input_dirs = [
    "../annotations/train/20180625_30bostadsområde_59.11937_18.10778_59",
    "../annotations/train/20180625_30gulf_59.10603_18.04176_69",
    "../annotations/train/20180625_30rödljus_59.12324_18.10953_60",
    "../annotations/train/20180625_motorväg1_59.19478_18.13729_04",
    "../annotations/train/20180625_motorväg_arbete_59.18077_18.15450_05",
    "../annotations/train/20180625_40_60_59.09411_18.03700_26",
    "../annotations/train/20180625_40xlbygg_59.12134_18.08344_65",
    "../annotations/train/20180625_70golfbanaregn1_59.11608_18.18978_48",
    "../annotations/train/20180625_motorväg73regn8röd_59.07639_18.07383_40",
    "../annotations/train/20180625_motorväg73regn9röd_59.09111_18.09308_41",
    "../annotations/train/20180625_30tungskola_59.10906_18.04773_68",
    "../annotations/train/20180625_motorväg2_59.15472_18.15508_07",
    "../annotations/train/20180625_motorväg3_59.13692_18.15838_08",
    "../annotations/train/20180625_70regn6vägarbete_59.09322_18.13531_55",
    "../annotations/train/20180625_motorväg73regn5_59.04958_17.99253_37",
    "../annotations/train/20180625_motorväg_arbete2_59.16804_18.15900_06",
    "../annotations/train/20180625_motorväg4_avfart_59.12278_18.13302_09",
    "../annotations/train/20180625_påfartmotorväg_59.06920_18.06256_30",


    "../annotations/val/20180625_30bostadsområde_59.11937_18.10778_59",
    "../annotations/val/20180625_30gulf_59.10603_18.04176_69",
    "../annotations/val/20180625_motorväg_arbete2_59.16804_18.15900_06",
    "../annotations/val/20180625_motorväg1_59.19478_18.13729_04",
    "../annotations/val/20180625_motorväg_arbete_59.18077_18.15450_05",
    "../annotations/val/20180625_40_60_59.09411_18.03700_26",
    "../annotations/val/20180625_40xlbygg_59.12134_18.08344_65",
    "../annotations/val/20180625_70golfbanaregn1_59.11608_18.18978_48",
    "../annotations/val/20180625_motorväg73regn8röd_59.07639_18.07383_40",
    "../annotations/val/20180625_motorväg73regn9röd_59.09111_18.09308_41",
    "../annotations/val/20180625_30tungskola_59.10906_18.04773_68",
    "../annotations/val/20180625_motorväg2_59.15472_18.15508_07",
    "../annotations/val/20180625_motorväg3_59.13692_18.15838_08",
    "../annotations/val/20180625_70regn6vägarbete_59.09322_18.13531_55",
    "../annotations/val/20180625_motorväg73regn5_59.04958_17.99253_37",
    "../annotations/val/20180625_motorväg4_avfart_59.12278_18.13302_09",
    "../annotations/val/20180625_påfartmotorväg_59.06920_18.06256_30",
]

output_base = "mask_annotation"

label_colors = {
    "lane_divider_marked": (255, 0, 0),
    "lane_left": (0, 255, 0),
    "lane_left_divider": (0, 0, 255),
    "lane_left_divider_marked": (255, 255, 0),
    "lane_left_edge": (255, 0, 255),
    "lane_left_edge_marked": (0, 255, 255),
    "lane_left_edge_solid_marked": (128, 0, 0),
    "lane_left_marked": (0, 128, 0),
    "lane_left_solid_marked": (0, 0, 128),
    "lane_middle_left_marked": (128, 128, 0),
    "lane_middle_right_exit_marked": (128, 0, 128),
    "lane_middle_right_marked": (0, 128, 128),
    "lane_right": (64, 0, 0),
    "lane_right_busstop": (0, 64, 0),
    "lane_right_edge": (0, 0, 64),
    "lane_right_edge_marked": (64, 64, 0),
    "lane_right_edge_solid_marked": (64, 0, 64),
    "lane_right_exit_marked": (0, 64, 64),
    "lane_right_marked": (192, 192, 0),
    "lane_right_road_edge": (192, 0, 192),
    "lane_right_road_edge_solid_marked": (0, 192, 192),
    "lane_right_solid_marked": (96, 96, 96),
}

for input_dir in input_dirs:
    split = "train" if "/train/" in input_dir else "val"
    video = os.path.basename(input_dir)
    output_dir = os.path.join(output_base, split, video)
    os.makedirs(output_dir, exist_ok=True)

    for filename in os.listdir(input_dir):
        if not filename.endswith(".json"):
            continue

        json_path = os.path.join(input_dir, filename)
        with open(json_path, "r") as f:
            data = json.load(f)

        imageHeight = data["imageHeight"]
        imageWidth = data["imageWidth"]
        mask = np.zeros((imageHeight, imageWidth, 3), dtype=np.uint8)

        for shape in data["shapes"]:
            label = shape["label"]
            color = label_colors.get(label, (255, 255, 255))  # vit = okänd label
            points = np.array(shape["points"], dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(mask, [points], isClosed=False, color=color, thickness=15)

        out_path = os.path.join(output_dir, filename.replace(".json", ".png"))
        cv2.imwrite(out_path, mask)

    print(f"✅ Färdig med {video} ({split})")

print("🎉 Alla maskbilder skapade!")
