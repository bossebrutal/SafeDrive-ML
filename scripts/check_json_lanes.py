import os
import glob
import json

# Anpassa dessa värden till din setup
IMG_WIDTH = 800
IMG_HEIGHT = 288  # eller t.ex. 720 om du kör i originalhöjd
annotation_dirs = [
    'annotations/',
    # lägg till fler mappar här...
]

def is_out_of_bounds(x, y):
    return x < 0 or x >= IMG_WIDTH or y < 0 or y >= IMG_HEIGHT

def check_json_file(json_path):
    with open(json_path, 'r') as f:
        data = json.load(f)

    lanes = data.get('lanes', [])
    h_samples = data.get('h_samples', [])

    issues = []

    for i, lane in enumerate(lanes):
        for y, x in zip(h_samples, lane):
            if x != -2:
                if is_out_of_bounds(x, y):
                    issues.append((i, x, y))
                break  # bara första punkten per lane
    return issues

def main():
    all_jsons = []
    for d in annotation_dirs:
        all_jsons.extend(glob.glob(os.path.join(d, "*.json")))

    print(f"🔍 Kollar totalt {len(all_jsons)} .json-filer...")

    total_issues = 0
    for json_path in all_jsons:
        issues = check_json_file(json_path)
        if issues:
            print(f"\n⚠️  {os.path.basename(json_path)}:")
            for lane_idx, x, y in issues:
                print(f"  - Lane {lane_idx}: startpunkt ({x}, {y}) ligger utanför [{IMG_WIDTH}x{IMG_HEIGHT}]")
            total_issues += len(issues)

    print(f"\n✅ Klart. Totalt {total_issues} felaktiga startpunkter hittades.")

if __name__ == "__main__":
    main()
