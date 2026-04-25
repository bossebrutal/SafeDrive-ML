import os
import json

# 🔧 Ange mapp du vill köra på
input_folder = '../annotations/250702/250702_40_tungelstaskola_x1_kväll'

# 🔧 Loggfil
log_file = os.path.join(input_folder, "flipped_linestrips.txt")

flipped_files = []

def is_flipped(points):
    """Returnera True om linjen går från top → botten (fel riktning)."""
    return points[0][1] < points[-1][1]

def process_json(json_path):
    changed = False

    with open(json_path, 'r') as f:
        data = json.load(f)

    for shape in data.get("shapes", []):
        if shape.get("shape_type") == "linestrip" and len(shape["points"]) >= 2:
            if is_flipped(shape["points"]):
                shape["points"].reverse()
                changed = True

    if changed:
        with open(json_path, 'w') as f:
            json.dump(data, f, indent=4)
        flipped_files.append(os.path.relpath(json_path, input_folder))
        print(f"[🔁] Flipped: {os.path.basename(json_path)}")

def process_folder(folder):
    for file in os.listdir(folder):
        if file.endswith(".json"):
            process_json(os.path.join(folder, file))

    if flipped_files:
        with open(log_file, 'w') as log:
            for entry in flipped_files:
                log.write(f"{entry}\n")
        print(f"\n✅ {len(flipped_files)} JSON-filer korrigerades och logg sparades till:\n{log_file}")
    else:
        print("✅ Inga filer behövde ändras.")

# 🚀 Kör
process_folder(input_folder)
