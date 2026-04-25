import os
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torchvision.utils import make_grid
from src.dataset_lane import LaneSegmentationDataset
from segmentation_models_pytorch import Unet
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torchvision.transforms.functional import to_pil_image

# Konfiguration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "checkpoints/lane_model_res50_best.pth"
SAVE_DIR = "inference_results"
N_CLASSES = 4
PALETTE = [(0, 0, 0), (0, 255, 0), (255, 0, 0), (0, 0, 255)]  # Svart, grön, röd, blå

# Skapa mapp om den inte finns
os.makedirs(SAVE_DIR, exist_ok=True)

# Transform för test
test_transform = A.Compose([
    A.Resize(288, 820),
    A.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    ToTensorV2()
])

# Ladda testdataset
test_dataset = LaneSegmentationDataset(
    image_dir="dataset/images/val",
    mask_dir="dataset/masks/val",
    file_list="dataset/val.txt",
    transform=test_transform
)

# Ladda modell
model = Unet(encoder_name="resnet50", encoder_weights=None, in_channels=3, classes=N_CLASSES)
checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(DEVICE)
model.eval()

def colorize_mask(mask, palette):
    color_mask = torch.zeros(3, *mask.shape)
    for cls, color in enumerate(palette):
        for c in range(3):
            color_mask[c][mask == cls] = color[c] / 255.0
    return color_mask

# Kör inference på första 10 bilderna
for idx in range(min(10, len(test_dataset))):
    image, mask = test_dataset[idx]
    input_tensor = image.unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(input_tensor)
        pred = torch.argmax(output.squeeze(), dim=0).cpu()

    input_img = to_pil_image((image * 0.5 + 0.5).clamp(0, 1))  # av-normalisera
    pred_color = to_pil_image(colorize_mask(pred, PALETTE))
    gt_color = to_pil_image(colorize_mask(mask, PALETTE))

    # Skapa collage
    fig, axs = plt.subplots(1, 3, figsize=(12, 4))
    axs[0].imshow(input_img)
    axs[0].set_title("Inputbild")
    axs[1].imshow(pred_color)
    axs[1].set_title("Prediktion")
    axs[2].imshow(gt_color)
    axs[2].set_title("Ground Truth")

    for ax in axs:
        ax.axis("off")

    plt.tight_layout()
    save_path = os.path.join(SAVE_DIR, f"result_{idx+1}.png")
    plt.savefig(save_path)
    plt.close()
    print(f"Sparad: {save_path}")