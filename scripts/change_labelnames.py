import os
import json

# 🔧 1. Ställ in mapp med dina LabelMe-jsonfiler:
input_dir = "../annotations/250717/250717_motorväg100_farstabro_mot_mölnvik_x1_sol"  # <- ändra till din mapp

# 🔧 2. Valfritt: Spara till ny mapp (annars sätt till None)
output_dir = None  # t.ex. "./renamed_json"

# 🎯 Mappningsregler baserat på vilka lanes som finns
def get_label_mapping(labels_in_file):
    labels_set = set(labels_in_file)

    if labels_set == {"turquoise_lane", "pink_lane", "orangeblue_lane"}:
        return {
            "turquoise_lane": "lane_left_edge_solid_marked",
            "pink_lane": "lane_middle_right_marked",
            "orangeblue_lane": "lane_right_edge_solid_marked"
        }
    elif labels_set == {"purple_lane", "turquoise_lane", "pink_lane"}:
        return {
            "purple_lane": "lane_left_edge_solid_marked",
            "turquoise_lane": "lane_middle_left_marked",
            "pink_lane": "lane_right_edge_marked"
        }
    elif labels_set == {"purple_lane", "turquoise_lane", "pink_lane", "orangeblue_lane"}:
        return {
            "purple_lane": "lane_left_edge_solid_marked",
            "turquoise_lane": "lane_middle_left_marked",
            "pink_lane": "lane_middle_right_marked",
            "orangeblue_lane": "lane_right_edge_marked"
        }
    elif labels_set == {"turquoise_lane", "pink_lane"}:
        return {
            "turquoise_lane": "lane_left_marked",
            "pink_lane": "lane_right_edge_marked"
        }
    else:
        return {}  # Inget att ändra

def rename_labels_in_json(json_path):
    with open(json_path, 'r') as f:
        data = json.load(f)

    original_labels = [shape["label"] for shape in data.get("shapes", [])]
    mapping = get_label_mapping(original_labels)

    if not mapping:
        print(f"[ℹ️] Skipped (no matching label set): {os.path.basename(json_path)}")
        return

    changed = False
    for shape in data.get("shapes", []):
        old_label = shape["label"]
        if old_label in mapping:
            shape["label"] = mapping[old_label]
            changed = True

    if changed:
        save_path = os.path.join(
            output_dir if output_dir else input_dir,
            os.path.basename(json_path)
        )
        with open(save_path, 'w') as f:
            json.dump(data, f, indent=4)
        print(f"[✅] Updated: {os.path.basename(json_path)}")

def batch_rename_labels(directory):
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    for filename in os.listdir(directory):
        if filename.endswith(".json"):
            json_path = os.path.join(directory, filename)
            rename_labels_in_json(json_path)

# 🔁 Kör
batch_rename_labels(input_dir)
