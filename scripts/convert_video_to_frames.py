import os
import cv2

def process_videos(input_dir):
    for filename in os.listdir(input_dir):
        if filename.startswith("260110_115936_003_FH"):
            video_path = os.path.join(input_dir, filename)
            video_name = os.path.splitext(filename)[0]
            output_dir = os.path.join("../safedrive-dashcam-annotations/annotations/260110_115936_003_FH/", video_name)
            # Check if output_dir exists and contains PNG files
            if os.path.exists(output_dir):
                png_files = [f for f in os.listdir(output_dir) if f.endswith('.png')]
                if png_files:
                    print(f"⏩ Skipping {filename} (already processed)")
                    continue
            os.makedirs(output_dir, exist_ok=True)
            extract_frames(video_path, output_dir)

def extract_frames(video_path, output_dir):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_rate = int(fps / 3) if fps > 0 else 1  # Extract 3 frames per second, avoid division by zero
    count = 0
    frame_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if count % frame_rate == 0:
            cropped_frame = crop_frame(frame)
            resized_frame = resize_frame(cropped_frame)
            frame_filename = f"frames_{frame_count:04d}.png"
            frame_path = os.path.join(output_dir, frame_filename)
            cv2.imwrite(frame_path, resized_frame)
            frame_count += 1

        count += 1

    cap.release()

def crop_frame(frame):
    height, width = frame.shape[:2]
    top_crop = int(height * 0.35)
    bottom_crop = int(height * 0.05)
    return frame[top_crop:height - bottom_crop, :]

def resize_frame(frame):
    return cv2.resize(frame, (1640, 590))

if __name__ == "__main__":
    input_directory = os.path.join("../safedrive-dashcam-annotations/raw_videos")
    process_videos(input_directory)