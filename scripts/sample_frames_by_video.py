import os
import pandas as pd
import shutil

# --- Inställningar ---
metadata_path = "../extracted_frames/frame_metadata_1_20.csv"
extracted_dir = "../extracted_frames"
output_dir_train = "../annotations/train"
output_dir_val = "../annotations/val"
os.makedirs(output_dir_train, exist_ok=True)
os.makedirs(output_dir_val, exist_ok=True)

# --- Läs metadata ---
df = pd.read_csv(metadata_path)

# --- Gruppvis sampling: var 5:e frame och split ---
for video_name, group in df.groupby("video"):
    video_out_dir_train = os.path.join(output_dir_train, video_name)
    video_out_dir_val = os.path.join(output_dir_val, video_name)
    # Hoppa över om mappen redan finns (dvs. denna video är redan hanterad)
    if os.path.exists(video_out_dir_train) or os.path.exists(video_out_dir_val):
        print(f"⏩ Hoppar över {video_name}, mapp finns redan.")
        continue

    sampled = group[group["frame_index"] % 5 == 0].reset_index(drop=True)
    n_total = len(sampled)
    n_train = int(n_total * 0.8)

    # Split
    train_frames = sampled.iloc[:n_train]
    val_frames = sampled.iloc[n_train:]

    # Skapa undermappar
    os.makedirs(video_out_dir_train, exist_ok=True)
    os.makedirs(video_out_dir_val, exist_ok=True)

    # Kopiera train
    for _, row in train_frames.iterrows():
        src = os.path.join(extracted_dir, video_name, row["filename"])
        dst = os.path.join(video_out_dir_train, row["filename"])
        if os.path.exists(src):
            shutil.copyfile(src, dst)

    # Kopiera val
    for _, row in val_frames.iterrows():
        src = os.path.join(extracted_dir, video_name, row["filename"])
        dst = os.path.join(video_out_dir_val, row["filename"])
        if os.path.exists(src):
            shutil.copyfile(src, dst)

print("✅ Sampling, split och kopiering klar!")