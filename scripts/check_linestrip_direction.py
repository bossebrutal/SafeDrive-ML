import os
import json
from datetime import datetime

# 🔧 Ange dina annoteringsmappar
annotation_dirs = [
    '../annotations/20180625_70regn4skog_59.09444_18.17923_50_val'
]

# 📁 Skapa loggmapp
log_dir = "inspection_logs"
os.makedirs(log_dir, exist_ok=True)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
log_path = os.path.join(log_dir, f"linestrip_analysis_{timestamp}.txt")
bad_files_path = os.path.join(log_dir, f"linestrip_bad_direction_{timestamp}.txt")

bad_files = []

def inspect_linestrips(json_path):
    with open(json_path, 'r') as f:
        data = json.load(f)

    result = []
    has_bad_direction = False

    for shape in data.get("shapes", []):
        if shape.get("shape_type") == "linestrip":
            label = shape.get("label", "unknown")
            points = shape.get("points", [])
            n = len(points)
            if n >= 2:
                start_y = points[0][1]
                end_y = points[-1][1]
                goes_up = start_y > end_y
                if not goes_up:
                    has_bad_direction = True
                result.append(
                    f"  - {label}: {n} points | y: {start_y:.1f} → {end_y:.1f} | {'✅' if goes_up else '❌'}"
                )
            else:
                result.append(f"  - {label}: ⚠️ Fewer than 2 points")

    return result, has_bad_direction

def process_all_annotations(directories):
    with open(log_path, "w") as full_log, open(bad_files_path, "w") as bad_log:
        for folder in directories:
            full_log.write(f"\n📂 Mapp: {folder}\n")
            for filename in sorted(os.listdir(folder)):
                if filename.endswith(".json"):
                    json_path = os.path.join(folder, filename)
                    relative_path = os.path.join(os.path.basename(folder), filename)
                    info, bad = inspect_linestrips(json_path)

                    if info:
                        full_log.write(f"\n📝 {relative_path} ({len(info)} lanes):\n")
                        for line in info:
                            full_log.write(line + "\n")

                    if bad:
                        bad_files.append(relative_path)
                        bad_log.write(relative_path + "\n")

    print(f"\n[✅] Fullständig logg sparad till: {log_path}")
    print(f"[⚠️] JSON med felriktade lanes sparade i: {bad_files_path}")

# ▶️ Kör
process_all_annotations(annotation_dirs)
