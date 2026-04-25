import os
import json
import shutil

# 🔧 Lista med mappar där JSON-filerna finns
input_dirs = [
    '../safedrive-dashcam-annotations/annotations/250625/250625_motorväg100_73_port73_regn_val'
]

def convert_polygon_to_linestrip(json_path):
    with open(json_path, 'r') as f:
        data = json.load(f)

    changed = False
    for shape in data.get("shapes", []):
        if shape.get("shape_type") == "polygon":
            shape["shape_type"] = "linestrip"
            changed = True

    if changed:
        with open(json_path, 'w') as f:
            json.dump(data, f, indent=4)
        return True
    return False

def backup_and_convert_folder(folder_path):
    backup_path = folder_path + "_polygons"

    if not os.path.exists(backup_path):
        shutil.copytree(folder_path, backup_path)
        print(f"[📦] Backup skapad: {backup_path}")
    else:
        print(f"[⚠️] Backup finns redan: {backup_path}")

    log_entries = []
    changed_count = 0
    total_json = 0

    for filename in os.listdir(folder_path):
        if filename.endswith(".json"):
            total_json += 1
            json_path = os.path.join(folder_path, filename)
            if convert_polygon_to_linestrip(json_path):
                log_entries.append(f"[✅] Konverterad: {filename}")
                changed_count += 1
            else:
                log_entries.append(f"[ℹ️] Ingen polygon: {filename}")

    # 📝 Spara logg per mapp
    percent = (changed_count / total_json * 100) if total_json else 0
    log_path = os.path.join(folder_path, "converted_log.txt")
    with open(log_path, 'w') as f:
        f.write(f"🚀 Logg för: {folder_path}\n")
        f.write(f"Totalt JSON-filer: {total_json}\n")
        f.write(f"Ändrade: {changed_count} ({percent:.1f}%)\n\n")
        f.write("\n".join(log_entries))
    print(f"[📝] Logg sparad ({changed_count}/{total_json} ändrade, {percent:.1f}%): {log_path}")

    return total_json, changed_count

def batch_convert_all(directories):
    total_all = 0
    changed_all = 0

    print("🔁 Startar konvertering...\n")

    for dir_path in directories:
        total, changed = backup_and_convert_folder(dir_path)
        total_all += total
        changed_all += changed

    print("\n📊 Slutlig summering:")
    print(f"Totalt JSON-filer: {total_all}")
    print(f"Totalt ändrade: {changed_all}")
    print(f"Totalt ändrade (%): {(changed_all / total_all * 100):.1f}%" if total_all else "Inga filer hittades.")

# ▶️ Kör
batch_convert_all(input_dirs)