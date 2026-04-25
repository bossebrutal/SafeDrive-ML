import os
import json

# 🔧 Ange din input/output-mapp
input_dir = '../safedrive-dashcam-annotations/annotations/250625/250625_motorväg100_73_port73_regn_val'
output_dir = "annotations_extended"
os.makedirs(output_dir, exist_ok=True)

def extend_to_border(p1, p2, width, height):
    """
    Förläng linjen (p1 → p2) till att träffa någon av bildens kanter (left, right, top, bottom).
    Returnera förlängda punkt.
    """
    x1, y1 = p1
    x2, y2 = p2
    dx = x2 - x1
    dy = y2 - y1

    if dx == 0 and dy == 0:
        return p1  # ingen rörelse → kan ej förlängas

    # Kolla alla fyra kanter
    candidates = []

    if dx != 0:
        # vänster kant
        t = (0 - x1) / dx
        y = y1 + t * dy
        if 0 <= y <= height:
            candidates.append([0, y])
        # höger kant
        t = (width - x1) / dx
        y = y1 + t * dy
        if 0 <= y <= height:
            candidates.append([width, y])

    if dy != 0:
        # toppkant
        t = (0 - y1) / dy
        x = x1 + t * dx
        if 0 <= x <= width:
            candidates.append([x, 0])
        # bottenkant
        t = (height - y1) / dy
        x = x1 + t * dx
        if 0 <= x <= width:
            candidates.append([x, height])

    if not candidates:
        return p1  # ingen förlängning kunde beräknas

    # Välj den punkt som ligger i samma riktning från p1 mot p2 (positiv t)
    for pt in candidates:
        t = (pt[0] - x1) / dx if dx != 0 else (pt[1] - y1) / dy
        if t > 0:
            return pt

    return p1  # om ingen giltig kandidat hittas

def process_json(filepath):
    with open(filepath, 'r') as f:
        data = json.load(f)

    width = data.get("imageWidth", 1640)
    height = data.get("imageHeight", 590)
    changed = False

    for shape in data["shapes"]:
        if shape["shape_type"] != "linestrip":
            continue

        pts = shape["points"]
        if len(pts) < 2:
            continue

        # Om första punkten är borta (eller fel), använd points[3] -> points[2] om möjligt
        if len(pts) >= 4 and (pts[0] is None or pts[0] == []):
            p_start, p_end = pts[3], pts[2]
            idx_start, idx_end = 3, 2
        else:
            p_start, p_end = pts[1], pts[0]
            idx_start, idx_end = 0, 1

        new_first = extend_to_border(p_start, p_end, width, height)
        # Om förlängningen inte går mot botten, byt till bottenkanten
        if new_first != p_start:
            if isinstance(new_first, list) and len(new_first) == 2:
                if new_first[1] < p_start[1]:
                    new_first = [new_first[0], height]
            shape["points"][idx_start] = new_first
            shape["points"][idx_end] = p_end
            changed = True

    if changed:
        # Spara direkt till originalfilen (skriv över)
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=4)
        print(f"[✅] Förlängde och sparade: {os.path.basename(filepath)}")
    else:
        print(f"[ℹ️] Ingen ändring: {os.path.basename(filepath)}")

# 🚀 Kör på alla JSON-filer
for file in os.listdir(input_dir):
    if file.endswith(".json"):
        process_json(os.path.join(input_dir, file))
