# SafeDrive Dashcam Lane Detection

PyTorch-based lane detection training and inference pipeline for dashcam footage.
The project trains a row-anchor lane model from PNG + JSON annotations and supports
both single-image and video inference.

## What This Project Does

- Trains a lane detector on custom dashcam data with JSON lane annotations.
- Uses row anchors and grid classification to predict lane positions.
- Predicts lane existence confidence for each lane.
- Exports checkpoints, metrics, and visualizations during training.
- Runs inference on images and videos with lane overlays.

## Tech Stack

- Python 3.10+
- PyTorch, torchvision
- OpenCV
- Albumentations
- NumPy, pandas, matplotlib
- TensorBoard (optional)

## Repository Structure

```text
.
├── train.py                    # Main training entrypoint
├── requirements.txt            # Python dependencies
├── src/
│   ├── lane_model.py           # Model + backbones
│   ├── dataset_lane.py         # Dataset, row anchors, label generation
│   ├── losses.py               # Training losses
│   ├── training_utils.py       # Metrics, plotting, utilities
│   └── data_paths.py           # Train/val data directories
├── scripts/
│   ├── infer_on_single_png.py  # Inference on one image
│   └── infer_on_video.py       # Inference on video
├── checkpoints/                # Saved model weights
├── logs/                       # CSV + TensorBoard logs
└── visualizations/             # Saved visual outputs
```

## Model Overview

- Supports multiple backbones (`resnet50`, `resnet34`, `resnet18`, `mobilenet_v3_small`, `efficientnet_b0`).
- Current training script uses `resnet50` backbone by default.
- Output tensor shape: `[B, NUM_LANES, NUM_ROW_ANCHORS, GRIDDING_NUM + 1]`.
- Loss combines focal classification loss and BCE lane-existence loss.

## Data Format

Each sample requires matching files with the same basename:

- `frame_0001.png`
- `frame_0001.json`

JSON files are expected to contain lane point lists under `shapes[*].points`.

Data directories are configured in `src/data_paths.py` via `train_dirs` and `val_dirs`.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Training

```bash
python train.py
```

Resume from checkpoint:

```bash
python train.py --resume --checkpoint checkpoints/best_model.pth
```

## Inference

Single image:

```bash
python scripts/infer_on_single_png.py input.png checkpoints/best_model.pth output.png
```

Video:

```bash
python scripts/infer_on_video.py input.mp4 checkpoints/best_model.pth output.mp4
```

## Outputs

- `checkpoints/best_model.pth` - best checkpoint by validation metric.
- `logs/training_metrics.csv` - epoch-level metrics.
- `logs/*` - TensorBoard and experiment logs.
- `visualizations/*` - qualitative lane visualizations.

## Notes

- This repository does not include the full training dataset.
- Update `src/data_paths.py` to point to your local annotation folders.
- If CUDA memory is limited, reduce `BATCH_SIZE` in `train.py`.

## Publish To GitHub

If this folder is not yet a git repository:

```bash
git init
git branch -M main
git add .
git commit -m "Initial commit: lane detection training pipeline"
```

Create a new empty GitHub repository, then connect and push:

```bash
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```

If you prefer SSH:

```bash
git remote add origin git@github.com:<your-username>/<your-repo>.git
git push -u origin main
```
