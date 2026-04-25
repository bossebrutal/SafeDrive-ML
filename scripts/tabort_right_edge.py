import os
import json
import sys

REMOVE_LABELS = {""}
RENAME_FROM = "lane_right_edge_marked"
RENAME_TO = "lane_right_edge_solid_marked"

def process_json(json_path):
    with open(json_path, 'r') as f:
        data = json.load(f)

    shapes = data.get("shapes", [])
    # Check if "lane_right_marked" is present
    has_right_marked = any(s.get("label") == RENAME_FROM for s in shapes)
    if not has_right_marked:
        return False  # Skip file

    # Remove unwanted labels
    shapes = [s for s in shapes if s.get("label") not in REMOVE_LABELS]
    # Rename label
    for s in shapes:
        if s.get("label") == RENAME_FROM:
            s["label"] = RENAME_TO
    data["shapes"] = shapes

    with open(json_path, 'w') as f:
        json.dump(data, f, indent=2)
    return True

def process_directory(annotation_dir):
    for root, _, files in os.walk(annotation_dir):
        for fname in files:
            if fname.endswith('.json'):
                json_path = os.path.join(root, fname)
                if process_json(json_path):
                    print(f"Processed {json_path}")
                else:
                    print(f"Skipped {json_path}")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python fix_lane_right_labels.py <annotation_dir>")
        sys.exit(1)
    process_directory(sys.argv[1])