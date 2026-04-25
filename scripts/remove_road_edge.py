import os
import json
import sys

def remove_lane_right_road_edge(json_path):
    with open(json_path, 'r') as f:
        data = json.load(f)

    shapes = data.get("shapes", [])
    new_shapes = [s for s in shapes if s.get("label") != "lane_right_road_edge"]
    removed = len(shapes) - len(new_shapes)
    data["shapes"] = new_shapes

    with open(json_path, 'w') as f:
        json.dump(data, f, indent=2)
    if removed > 0:
        print(f"Processed {json_path}: removed {removed} 'lane_right_road_edge' shapes.")

def process_directory(annotation_dir):
    for fname in os.listdir(annotation_dir):
        if fname.endswith('.json'):
            json_path = os.path.join(annotation_dir, fname)
            remove_lane_right_road_edge(json_path)

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python remove_lane_right_road_edge_from_dir.py <annotation_dir>")
        sys.exit(1)
    process_directory(sys.argv[1])