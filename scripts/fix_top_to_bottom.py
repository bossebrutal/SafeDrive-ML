import os
import json

# 🔧 Ange mapp med JSON-filer
input_dir = '../annotations/20180625_70gbhagarregn2_59.10478_18.18671_49'


def delete_first_point(json_path):
    with open(json_path, 'r') as f:
        data = json.load(f)

    changed = False

    for shape in data.get("shapes", []):
        if shape.get("shape_type") == "linestrip":
            points = shape["points"]
            if len(points) > 1:
                shape["points"] = points[1:]
                changed = True

    if changed:
        with open(json_path, 'w') as f:
            json.dump(data, f, indent=4)
        print(f"[🗑️] Första punkt raderad: {os.path.basename(json_path)}")
    else:
        print(f"[ℹ️] Ingen ändring: {os.path.basename(json_path)}")

# 🚀 Kör på alla JSON-filer i mappen
for file in os.listdir(input_dir):
    if file.endswith(".json"):
        delete_first_point(os.path.join(input_dir, file))