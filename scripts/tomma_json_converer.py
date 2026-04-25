import os
import json
import base64

# Justera sökväg om nödvändigt
annotations_root = "../safedrive-dashcam-annotations/annotations/260110"

# Minimal mall för en tom .json
def create_empty_annotation(image_filename, image_base64=None):
    return {
        "version": "5.8.2",
        "flags": {},
        "shapes": [],
        "imagePath": image_filename,
        "imageData": image_base64 or None
    }

# Hitta mappar som innehåller 'tomma'
for folder in os.listdir(annotations_root):
    if "tomma" not in folder.lower():
        continue

    folder_path = os.path.join(annotations_root, folder)
    if not os.path.isdir(folder_path):
        continue

    print(f"📝 Skapar tomma annotationer i: {folder_path}")

    for filename in os.listdir(folder_path):
        if filename.endswith(".png"):
            json_filename = os.path.splitext(filename)[0] + ".json"
            json_path = os.path.join(folder_path, json_filename)

            # Läs bild och konvertera till base64
            image_path = os.path.join(folder_path, filename)
            with open(image_path, "rb") as f:
                image_data = base64.b64encode(f.read()).decode("utf-8")

            annotation = create_empty_annotation(filename, image_data)

            with open(json_path, "w") as f:
                json.dump(annotation, f, indent=2)

    print(f"✅ Klar med: {folder}")

print("🎯 Alla tomma annotationer genererade.")
