'''
import os
import glob
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from src.dataset_lane import LaneDataset, create_lane_labels_from_points, GRIDDING_NUM, NUM_LANES, IMG_HEIGHT, IMG_WIDTH
from src.lane_model import LaneModel
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

# --- ENKLA INSTÄLLNINGAR ---
NUM_EPOCHS = 100
BATCH_SIZE = 8
LEARNING_RATE = 1e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- DATA PATHS ---
train_dirs = [
    'annotations/20180625_motorväg100_1_59.19478_18.13729_04',
    'annotations/20180625_motorväg100_73regn8röd_59.07639_18.07383_40',
    'annotations/20180625_motorväg100_73regn9röd_59.09111_18.09308_41',
    'annotations/20180625_motorväg100_2_59.15472_18.15508_07',
    'annotations/20180625_motorväg100_3_59.13692_18.15838_08',
    'annotations/20180625_motorväg100_4_avfart_59.12278_18.13302_09',
    'annotations/250702_motorväg100_port73_farstav_x1_kväll',
]

val_dirs = [
    'annotations/20180625_motorväg100_73regn1_59.05843_18.01211_32_val',
    'annotations/250619_motorväg100_påfartberga_mulet_val',
    'annotations/250702_motorväg100_påfart_VH_x1_kväll_val',
    'annotations/250625_motorväg100_länna_vega_val',
]

# --- DATASET FUNKTIONER ---
def gather_image_label_pairs(dirs):
    image_paths, label_paths = [], []
    for d in dirs:
        for img in sorted(glob.glob(os.path.join(d, "*.png"))):
            base = os.path.splitext(os.path.basename(img))[0]
            label = os.path.join(d, base + ".json")
            if os.path.exists(label):
                image_paths.append(img)
                label_paths.append(label)
    return image_paths, label_paths
       # focal_loss = self.alpha * (1 - pt) ** adaptive_gamma * ce_loss
        
        return focal_loss.mean()
    
    def update_gamma(self, epoch, total_epochs):
        # Gradually reduce gamma as training progresses
        progress = epoch / total_epochs
        self.adaptive_gamma = self.gamma * (1 - 0.3 * progress)

# --- Label Smoothing Loss ---
class LabelSmoothingLoss(nn.Module):
    def __init__(self, classes, smoothing=0.1, ignore_index=None):
        super(LabelSmoothingLoss, self).__init__()
        self.confidence = 1.0 - smoothing
        self.smoothing = smoothing
        self.classes = classes
        self.ignore_index = ignore_index
        
    def forward(self, pred, target):
        pred = pred.log_softmax(dim=-1)
        with torch.no_grad():
            true_dist = torch.zeros_like(pred)
            true_dist.fill_(self.smoothing / (self.classes - 1))
            
            # Handle ignore_index
            if self.ignore_index is not None:
                mask = target != self.ignore_index
                true_dist[mask].scatter_(1, target[mask].unsqueeze(1), self.confidence)
            else:
                true_dist.scatter_(1, target.unsqueeze(1), self.confidence)
                
        return torch.mean(torch.sum(-true_dist * pred, dim=-1))

# --- Moving Average Validation för små val-sets ---
class MovingAverageValidator:
    """Hanterar validation metrics med glidande medelvärde för små val-sets"""
    def __init__(self, window_size=5, min_epochs=3):
        self.window_size = window_size
        self.min_epochs = min_epochs
        self.miou_history = []
        self.loss_history = []
        
    def add_metrics(self, miou, loss):
        self.miou_history.append(miou)
        self.loss_history.append(loss)
        
        # Behåll endast senaste window_size värden
        if len(self.miou_history) > self.window_size:
            self.miou_history.pop(0)
            self.loss_history.pop(0)
    
    def get_smoothed_metrics(self):
        if len(self.miou_history) < self.min_epochs:
            return None, None
        
        avg_miou = sum(self.miou_history) / len(self.miou_history)
        avg_loss = sum(self.loss_history) / len(self.loss_history)
        return avg_miou, avg_loss
    
    def should_update_best(self, current_best_miou, threshold=0.001):
        """Avgör om modellen ska sparas baserat på glidande medelvärde"""
        avg_miou, _ = self.get_smoothed_metrics()
        if avg_miou is None:
            return False
        return avg_miou > current_best_miou + threshold

# --- Curriculum Learning Scheduler ---
class CurriculumScheduler:
    def __init__(self, total_epochs, warmup_epochs=10):
        self.total_epochs = total_epochs
        self.warmup_epochs = warmup_epochs
        self.current_epoch = 0
        
    def get_difficulty_weight(self):
        """Returns weight for hard vs easy samples"""
        if self.current_epoch < self.warmup_epochs:
            return 0.3  # Start with easier samples
        else:
            progress = (self.current_epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
            return 0.3 + 0.7 * progress  # Gradually increase difficulty
    
    def step(self):
        self.current_epoch += 1

# --- Konstanter ---
# ✅ INGEN ROW ANCHORS LÄNGRE! Använder direkta y-koordinater från annotationer
# Detta ger exakt representation av dina handgjorda annotationer

IMG_WIDTH = 800
IMG_HEIGHT = 288
GRIDDING_NUM = 200
NUM_LANES = 4
NUM_EPOCHS = 150  # Öka för längre träning med bättre anti-overfitting

# 🎯 ANTI-OVERFITTING OPTIMERAT FÖR MOTORWAY_100 (653 train + 16 val bilder)
NUM_WORKERS = 4  # Optimal för din CPU/GPU balans
BATCH_SIZE = 10   # MINSKA ytterligare för ännu bättre generalization med små val-set

# Learning rates - OPTIMERAT för lång, stabil träning
LEARNING_RATE = 4e-05     # Lite lägre för stabilare konvergens över många epochs
LR_BACKBONE = 4e-06       # Matchande ratio för konsistent backbone learning

WARMUP_EPOCHS = 6       # Längre warmup för gradvis anpassning till data
WARMUP_FACTOR = 0.003   # Mjukare start för minimal initial overfitting

# Gradient clipping för stabilitet - OPTIMERAT
GRAD_CLIP_NORM = 0.15   # Striktare clipping för förhindra gradient explosions

# Curriculum learning - FÖRBÄTTRAT för gradvis lärande
USE_CURRICULUM = True
CURRICULUM_WARMUP = 8   # Längre gradvis inlärning för mindre dataset

# Advanced training techniques - BALANSERAT för optimal regularization
USE_MIXUP = True
MIXUP_ALPHA = 0.15     # Lite mindre aggressiv för stabilare training
USE_CUTMIX = False     # Håll disabled för första fas
CUTMIX_ALPHA = 0.25    # För framtida användning
CUTMIX_PROB = 0.05     # Mycket försiktig cutmix

# Anti-overfitting - OPTIMERAT för lång träning
WEIGHT_DECAY = 4e-3     # Lite hårdare för ännu bättre generalization
DROPOUT_RATE = 0.45     # Högre dropout för mindre dataset
EARLY_STOP_DELTA = 0.003  # Känsligare delta för bättre early stopping

# Label smoothing för bättre generalization
LABEL_SMOOTHING = 0.12  # Lite högre för bättre robusthet

# Stochastic depth för regularization
STOCHASTIC_DEPTH = 0.12  # Lite högre för bättre regularization

# Exponential Moving Average för stabilare träning
USE_EMA = True
EMA_DECAY = 0.9995      # Smooth model weights över tid

torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

torch.backends.cudnn.deterministic = False  # Bättre prestanda
torch.backends.cudnn.benchmark = True       # Optimera för konsekvent input size

# Mixed precision training
scaler = torch.cuda.amp.GradScaler() if torch.cuda.is_available() else None

# --- Mixup/CutMix Functions ---
def mixup_data(x, y, alpha=1.0, use_cuda=True):
    """Returns mixed inputs, pairs of targets, and lambda"""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = x.size()[0]
    if use_cuda:
        index = torch.randperm(batch_size).cuda()
    else:
        index = torch.randperm(batch_size)

    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

def cutmix_data(x, y, alpha=1.0):
    """Apply CutMix augmentation"""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    
    batch_size = x.size()[0]
    index = torch.randperm(batch_size)
    
    # Get random bounding box
    W = x.size()[2]
    H = x.size()[3]
    cut_rat = np.sqrt(1. - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)
    
    # Random center
    cx = np.random.randint(W)
    cy = np.random.randint(H)
    
    # Clamp to bounds
    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)
    
    # Apply cutmix
    x[:, :, bbx1:bbx2, bby1:bby2] = x[index, :, bbx1:bbx2, bby1:bby2]
    
    # Adjust lambda
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (W * H))
    
    return x, y, y[index], lam

# --- Adaptive Augmentation ---
def get_adaptive_augmentation(epoch, total_epochs):
    """Get augmentation strength based on training progress - OPTIMERAT för motorway_100 med mindre aggressiv start"""
    progress = epoch / total_epochs
    
    # MINDRE aggressiv augmentation i början för bättre konvergens
    base_strength = 0.3 + 0.4 * progress  # Mjukare start, öka senare
    
    return A.Compose([
        # Geometriska transformationer - MÅTTLIG aggressivitet för bättre konvergens
        A.OneOf([
            A.ShiftScaleRotate(
                shift_limit=0.02 + 0.03 * progress,  # MINDRE shift för stabilare träning
                scale_limit=0.04 + 0.04 * progress,  # MINDRE scale variation
                rotate_limit=2 + int(2 * progress),  # MINDRE rotation för motorway_100
                border_mode=0, 
                p=0.5 + 0.2 * progress  # LÄGRE sannolikhet för stabilitet
            ),
            A.Perspective(scale=(0.02 + 0.03 * progress, 0.05 + 0.05 * progress), p=0.2 + 0.2 * progress),
            A.ElasticTransform(alpha=0.3 + 0.3 * progress, sigma=8, p=0.1 + 0.1 * progress),  # MINDRE elastisk deformation
        ], p=0.4 + 0.3 * progress),  # LÄGRE sannolikhet för geometriska transforms
        
        # Ljusförändringar - MÅTTLIG variation för bättre konvergens
        A.OneOf([
            A.RandomBrightnessContrast(
                brightness_limit=0.1 + 0.1 * progress,  # MINDRE variation för stabilitet
                contrast_limit=0.1 + 0.1 * progress, 
                p=0.5 + 0.2 * progress
            ),
            A.HueSaturationValue(
                hue_shift_limit=5 + int(5 * progress), 
                sat_shift_limit=10 + int(10 * progress), 
                val_shift_limit=10 + int(10 * progress), 
                p=0.3 + 0.2 * progress
            ),
            A.CLAHE(clip_limit=2.0 + 1.0 * progress, p=0.2 + 0.1 * progress),
            A.RandomGamma(gamma_limit=(80, 120), p=0.15 + 0.1 * progress),  # MINDRE gamma variation
        ], p=0.6 + 0.2 * progress),  # LÄGRE sannolikhet för ljusförändringar

        # Vädereffekter - MYCKET VIKTIGT för motorway_100 (regn, dimma etc)
        A.OneOf([
            A.RandomRain(blur_value=2, brightness_coefficient=0.9, p=0.4 + 0.2 * progress),
            A.RandomFog(fog_coef_lower=0.08, fog_coef_upper=0.35, p=0.3 + 0.2 * progress),
            A.RandomSunFlare(flare_roi=(0, 0, 1, 0.5), angle_lower=0, p=0.15 + 0.15 * progress),  # Ny: sol-flare
        ], p=0.5 + 0.3 * progress),  # MYCKET mer vädereffekter för robusthet

        # Blur och noise - mer aggressivt för motorway hastigheter
        A.OneOf([
            A.MotionBlur(blur_limit=5 + int(3 * progress), p=0.25 + 0.2 * progress),
            A.GaussNoise(var_limit=(8, 35 + int(25 * progress)), p=0.25 + 0.2 * progress),
            A.GaussianBlur(blur_limit=(1, 3), p=0.2 + 0.15 * progress),  # Ny: gaussian blur
        ], p=0.25 + 0.2 * progress),

        # Nya augmentationer för mer variation
        A.OneOf([
            A.GridDistortion(num_steps=5, distort_limit=0.15, p=0.2 + 0.15 * progress),
            A.CoarseDropout(max_holes=3, max_height=20, max_width=20, p=0.15 + 0.15 * progress),
        ], p=0.2 + 0.2 * progress),

        A.HorizontalFlip(p=0.5),
        A.Resize(288, IMG_WIDTH),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

# --- Initial transforms ---
train_transform = get_adaptive_augmentation(0, NUM_EPOCHS)

val_transform = transforms.Compose([
    transforms.Resize((288, IMG_WIDTH)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# --- Paths - ENDAST MOTORWAY_100 ROAD TYPE ---
# 🚦 FOKUS PÅ MOTORWAY_100: Börja smått och bygg upp kvaliteten
print("🎯 TRÄNAR ENDAST MOTORWAY_100 ROAD TYPE")
print("   • Fokuserar på högkvalitativa annotationer")
print("   • Enkelt att lägga till fler road types senare")
print("   • Bättre kontroll över träningskvalitet")

# MOTORWAY_100 training datasets (uppdaterade annotationer)
train_dirs = [
   
    # Nya bättre annotationer
    'annotations/20180625_motorväg100_1_59.19478_18.13729_04',
    'annotations/20180625_motorväg100_73regn8röd_59.07639_18.07383_40',
    'annotations/20180625_motorväg100_73regn9röd_59.09111_18.09308_41',
    'annotations/20180625_motorväg100_2_59.15472_18.15508_07',
    'annotations/20180625_motorväg100_3_59.13692_18.15838_08',
    'annotations/20180625_motorväg100_4_avfart_59.12278_18.13302_09',
    'annotations/250702_motorväg100_port73_farstav_x1_kväll',
]

# MOTORWAY_100 validation datasets
val_dirs = [
    'annotations/20180625_motorväg100_73regn1_59.05843_18.01211_32_val',
    'annotations/250619_motorväg100_påfartberga_mulet_val',
    'annotations/250702_motorväg100_påfart_VH_x1_kväll_val',
    'annotations/250625_motorväg100_länna_vega_val',
]

# 📝 FÖR ATT LÄGGA TILL FLER ROAD TYPES SENARE:
# 1. Lägg till motsvarande datasets i train_dirs och val_dirs
# 2. Justera BATCH_SIZE om dataset blir mycket större
# 3. Överväg att öka NUM_EPOCHS för mer komplex data
# 4. Testa med de nuvarande hyperparametrarna först

# EXEMPEL FÖR FRAMTIDA UTVIDGNING:
# Motorway_70:
#   'annotations/250625_motorväg70_centralbron',
#   'annotations/250625_motorväg70_gullmarsplan', 
#   'annotations/250625_motorväg70_73_sköndal',
#   osv...
# 
# Urban/City:
#   'annotations/250625_stan_fleminggatan',
#   'annotations/250702_stan_hornsgatan_x1',
#   osv...
# 
# Rural/Residential:
#   'annotations/20180625_30bostadsområde_59.11937_18.10778_59',
#   'annotations/250705_30_bostadsområde_putsade_hus_x1_regn',
#   osv...

def gather_image_label_pairs(dirs):
    image_paths = []
    label_paths = []
    for d in dirs:
        pngs = sorted(glob.glob(os.path.join(d, "*.png")))
        for png in pngs:
            base = os.path.splitext(os.path.basename(png))[0]
            json_path = os.path.join(d, base + ".json")
            if os.path.exists(json_path):
                image_paths.append(png)
                label_paths.append(json_path)
            else:
                print(f"⚠️  Ingen label till: {png}")
    return image_paths, label_paths

train_image_paths, train_label_paths = gather_image_label_pairs(train_dirs)
val_image_paths, val_label_paths = gather_image_label_pairs(val_dirs)

print(f"✅ MOTORWAY_100 DATASET STATISTIK:")
print(f"   🚂 Träningsbilder: {len(train_image_paths)}")
print(f"   ✅ Valideringsbilder: {len(val_image_paths)}")
print(f"   📊 Total: {len(train_image_paths) + len(val_image_paths)} bilder")
print(f"   🔄 Batches per epoch: {len(train_image_paths) // BATCH_SIZE}")
print(f"   ⏱️  Ungefärlig träningstid per epoch: {(len(train_image_paths) // BATCH_SIZE) * 2}s")

# Validera att vi faktiskt har motorway_100 data
if len(train_image_paths) == 0:
    print("❌ VARNING: Inga träningsbilder hittades!")
    print("🔍 Kontrollera att annotation-mapparna existerar")
    print("📁 Förväntade mappar:")
    for train_dir in train_dirs:
        exists = "✅" if os.path.exists(train_dir) else "❌"
        print(f"   {exists} {train_dir}")
elif len(train_image_paths) < 100:
    print("⚠️  VARNING: Mycket få träningsbilder (<100)")
    print("💡 Överväg att lägga till fler motorway_100 datasets")
elif len(train_image_paths) > 2000:
    print("✅ Bra mängd träningsdata för motorway_100!")
else:
    print("✅ Lagom mängd träningsdata för fokuserad träning")

for img_path, lbl_path in zip(train_image_paths + val_image_paths, train_label_paths + val_label_paths):
    assert os.path.splitext(os.path.basename(img_path))[0] == os.path.splitext(os.path.basename(lbl_path))[0], \
        f"Mismatch: {img_path} vs {lbl_path}"

train_dataset = LaneDataset(
    train_image_paths, train_label_paths,
    griding_num=GRIDDING_NUM,
    transform=train_transform
)
val_dataset = LaneDataset(
    val_image_paths, val_label_paths,
    griding_num=GRIDDING_NUM,
    transform=val_transform
)

train_loader = DataLoader(
    train_dataset, 
    batch_size=BATCH_SIZE, 
    shuffle=True, 
    drop_last=True, 
    num_workers=NUM_WORKERS,
    pin_memory=True,  # Snabbare GPU transfer
    persistent_workers=True,  # Behåll workers mellan epochs
    prefetch_factor=2  # Preload batches
)
val_loader = DataLoader(
    val_dataset, 
    batch_size=BATCH_SIZE, 
    shuffle=False, 
    drop_last=False, 
    num_workers=NUM_WORKERS,
    pin_memory=True,
    persistent_workers=True,
    prefetch_factor=2
)

csv_path = "logs/lane_motorway100_v1/metrics.csv"  # Dedikerad logg för motorway_100
os.makedirs(os.path.dirname(csv_path), exist_ok=True)
with open(csv_path, mode='w', newline='') as f:
    writer_csv = csv.writer(f)
    header = (
        ["epoch", "loss", "acc", "miou"] + [f"lane{i+1}_iou" for i in range(NUM_LANES)] +
        ["val_loss", "val_acc", "val_miou"] + [f"val_lane{i+1}_iou" for i in range(NUM_LANES)]
    )
    writer_csv.writerow(header)

def calculate_iou(preds, labels, griding_num, num_lanes):
    """
    Calculate IoU for lane detection utan row_anchors - använder direkt y-koordinater
    """
    return calculate_iou_improved(preds, labels, griding_num, IMG_HEIGHT)


def denormalize(tensor, mean, std):
    for t, m, s in zip(tensor, mean, std):
        t.mul_(s).add_(m)
    return tensor

def extrapolate_lane_points(points, target_y_range):
    """
    Extrapolera lane-punkter till ett större y-intervall.
    
    Args:
        points: Lista av (x, y) tupler
        target_y_range: Lista av y-koordinater att extrapolera till
    
    Returns:
        Lista av extrapolerade (x, y) punkter
    """
    if len(points) < 2:
        return points
    
    # Sortera punkter efter y-kordinat
    points = sorted(points, key=lambda p: p[1])
    xs, ys = zip(*points)
    
    # Skapa polynom-fit för extrapolering (2:a eller 3:e graden beroende på antal punkter)
    degree = min(len(points) - 1, 3)
    if degree >= 1:
        # Använd numpy för polynom-fit
        import numpy as np
        coeffs = np.polyfit(ys, xs, degree)
        poly_func = np.poly1d(coeffs)
        
        # Extrapolera till target y-range
        extrapolated_points = []
        for y in target_y_range:
            if min(ys) <= y <= max(ys):
                # Interpolera inom befintligt intervall
                x = np.interp(y, ys, xs)
            else:
                # Extrapolera utanför befintligt intervall
                x = poly_func(y)
            extrapolated_points.append((int(x), y))
        
        return extrapolated_points
    
    return points

# --- Model ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = LaneModel(pretrained=True).to(device)
freeze_backbone_until = 3  # MYCKET KORTARE för att minska overfitting

for param in model.backbone.parameters():
    param.requires_grad = True
    
# ✅ Initialize enhanced feedback system - UPPDATERAT UTAN ROW_ANCHORS
print("🔧 Initializing enhanced training feedback system...")

# Enhanced visualization settings
ENHANCED_VIS_FREQ = 1  # Create enhanced visualizations EVERY epoch (especially important for first few epochs)
DASHBOARD_FREQ = 10    # Create training dashboard every 10 epochs

# --- Loss and Optimizer ---
# Förbättrad loss-funktion med avancerade tekniker
class_weights = torch.ones(GRIDDING_NUM + 1, device=device)
class_weights[:GRIDDING_NUM] = 1.0  # Normala vikter för lane positioner

# Skapa balanserad loss-funktion - OPTIMERAT för långsiktig träning
enhanced_loss_fn = create_balanced_loss(
    gamma=1.2,                  # Mildare focal loss för stabilare träning
    alpha=1.0,                  # Focal loss alpha
    weight=class_weights,       # Class weights
    ignore_index=GRIDDING_NUM,  # Ignorera tom position
    consistency_weight=0.025,   # Balanserad consistency för långvarig träning
    geometry_weight=0.006,      # Försiktig geometry weight för stabilitet
    confidence_weight=0.012     # Balanserad confidence för anti-overfitting
)

# Bakåtkompatibilitet - FIXAD enklare loss som fallback
simple_loss_fn = SimpleFocalLoss(gamma=2, weight=class_weights, ignore_index=GRIDDING_NUM)
criterion_cls = AdaptiveFocalLoss(gamma=2, weight=class_weights, ignore_index=GRIDDING_NUM)
# Balanserade weights för lane existence - mer jämnt 
lane_weights = torch.tensor([0.8, 0.8, 1.0, 0.8], device=device)  # Mer balanserat
criterion_exist = nn.BCEWithLogitsLoss(pos_weight=lane_weights)
optimizer = optim.AdamW([  # Använd AdamW för bättre regularization
    {'params': model.backbone.parameters(), 'lr': LR_BACKBONE},
    {'params': [p for n, p in model.named_parameters() if "backbone" not in n], 'lr': LEARNING_RATE}
], weight_decay=WEIGHT_DECAY, betas=(0.9, 0.999))  # ÖKA weight decay för anti-overfitting

warmup_scheduler = LambdaLR(optimizer, lr_lambda=lambda epoch: WARMUP_FACTOR + (1 - WARMUP_FACTOR) * epoch / WARMUP_EPOCHS)
# Använd enklare CosineAnnealing för stabilare learning
main_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=NUM_EPOCHS-WARMUP_EPOCHS, eta_min=1e-7  # Enklare cosine decay
)

# Lägg till ReduceLROnPlateau som backup för plateau-hantering
plateau_scheduler = ReduceLROnPlateau(
    optimizer, mode='max', factor=0.8, patience=6, verbose=True, 
    threshold=0.005, min_lr=5e-8  # Konservativare LR reduction för längre träning
)

scheduler = SequentialLR(optimizer, schedulers=[warmup_scheduler, main_scheduler], milestones=[WARMUP_EPOCHS])

# --- Exponential Moving Average (EMA) för stabilare träning ---
class ModelEMA:
    def __init__(self, model, decay=0.9995, warmup_epochs=0):
        self.module = deepcopy(model)
        self.module.eval()
        self.decay = decay
        self.warmup_epochs = warmup_epochs
        self.updates = 0
        
    def update(self, model):
        self.updates += 1
        d = self.decay
        
        # Warmup EMA decay
        if self.updates <= self.warmup_epochs:
            d = min(self.decay, self.updates / self.warmup_epochs)
            
        with torch.no_grad():
            for ema_param, model_param in zip(self.module.parameters(), model.parameters()):
                ema_param.data.mul_(d).add_(model_param.data, alpha=1 - d)

# Initialize EMA if enabled
ema_model = ModelEMA(model, decay=EMA_DECAY, warmup_epochs=WARMUP_EPOCHS) if USE_EMA else None

# --- TensorBoard Logging ---
writer = SummaryWriter(log_dir="logs/lane_motorway100_v1")  # Dedikerad logg för motorway_100

# Helper function to safely log scalar values to TensorBoard
def safe_log_scalar(writer, tag, value, step):
    """Safely log scalar values to TensorBoard, handling None/NaN/inf values"""
    import math
    if value is None:
        print(f"⚠️  Warning: Skipping TensorBoard log for {tag} - value is None")
        return
    
    # Handle tensor values
    if hasattr(value, 'item'):
        try:
            value = value.item()
        except:
            print(f"⚠️  Warning: Could not extract item from {tag} - skipping")
            return
    
    # Check for NaN or infinity
    if not isinstance(value, (int, float)) or math.isnan(value) or math.isinf(value):
        print(f"⚠️  Warning: Skipping TensorBoard log for {tag} - invalid value: {value}")
        return
    
    try:
        writer.add_scalar(tag, value, step)
    except Exception as e:
        print(f"⚠️  Warning: Failed to log {tag} to TensorBoard: {e}")

# --- Curriculum Learning ---
curriculum_scheduler = CurriculumScheduler(NUM_EPOCHS, CURRICULUM_WARMUP) if USE_CURRICULUM else None

resume = False
start_epoch = 0
best_loss = float('inf')
best_miou = 0.0
backbone_frozen = True

# Early stopping - OPTIMERAT för lång, stabil träning
patience = 20  # Längre patience för bättre konvergens över många epochs
patience_counter = 0
early_stop = False

# Skapa moving average validator för stabilare early stopping
moving_avg_validator = MovingAverageValidator(window_size=5, min_epochs=5)  # Större fönster för stabilitet

# Ladda bästa modell som startpunkt - DISABLED för ny träning på motorway_100
best_model_path = "checkpoints/motorway100_best_model.pth"
resume = False  # Starta från början med motorway_100 endast
start_epoch = 0
if False:  # Disable resume för clean start med motorway_100
    print(f"🔄 Återupptar från {best_model_path}")
    
    checkpoint = torch.load(best_model_path, map_location=device)
    model.load_state_dict(checkpoint)
    
    best_loss = float('inf')
    best_miou = 0.0
    
    for param in model.backbone.parameters():
        param.requires_grad = True
    backbone_frozen = False
    
    print(f"✅ Modell laddad - startar med unfrozen backbone")
else:
    print("� STARTAR NY TRÄNING MED MOTORWAY_100 ENDAST")
    print("🎯 FÖRDELAR MED FOKUSERAT DATASET:")
    print("   • Högre kvalitet annotationer (du har uppdaterat dessa)")
    print("   • Konsekvent road type (bättre konvergens)")
    print("   • Enklare att debugga och förbättra")
    print("   • Snabbare träning och iteration")
    print("🔧 OPTIMERAT FÖR MOTORWAY_100:")
    print(f"   • Högre learning rates ({LEARNING_RATE:.0e}/{LR_BACKBONE:.0e}) för snabbare konvergens")
    print(f"   • Kortare patience ({patience}) för snabbare feedback")
    print(f"   • Mer aggressiv augmentation för mindre dataset")
    print(f"   • Batch size {BATCH_SIZE} (50-75 batches/epoch)")
    print(f"   • Förväntad träningslängd: 25-40 epochs till bra resultat")
    print(f"   • Mål mIoU: 0.3-0.6 för specifikt motorway_100")
    print("\n💡 NÄSTA STEG EFTER BRA RESULTAT:")
    print("   1. Lägg till motorway_70 datasets")
    print("   2. Sedan urban/city datasets") 
    print("   3. Till sist residential/rural datasets")
    print("   4. Justera hyperparametrar vid varje steg")
    best_loss = float('inf')
    best_miou = 0.0
    backbone_frozen = True

# --- Training Loop ---
for epoch in range(start_epoch, NUM_EPOCHS):
    if early_stop:
        print("🛑 Träning stoppad pga early stopping")
        break
        
    epoch_lane_ious = [0 for _ in range(NUM_LANES)]

    if not resume:  # Bara frys backbone om vi inte resumar från epoch 25
        if epoch < freeze_backbone_until:
            for param in model.backbone.parameters():
                param.requires_grad = False
            print(f"[Epoch {epoch+1}] Backbone is FROZEN")
        else:
            if backbone_frozen:  # detta körs bara en gång när den låses upp
                for param in model.backbone.parameters():
                    param.requires_grad = True
                print(f"[Epoch {epoch+1}] 🔓 Backbone is UNFROZEN – sänker LR till {LR_BACKBONE:.0e}")

                # Sänk learning rate för backbone
                optimizer.param_groups[0]['lr'] = LR_BACKBONE
                backbone_frozen = False  # flagga så vi inte gör detta igen
            else:
                print(f"[Epoch {epoch+1}] Backbone is UNFROZEN")
    else:
        print(f"[Epoch {epoch+1}] Backbone is UNFROZEN (resumed from epoch 25)")

    model.train()
    total_loss = 0
    epoch_acc = 0
    epoch_miou = 0
    
    # Update curriculum learning
    if curriculum_scheduler:
        curriculum_scheduler.step()
    
    # Update adaptive augmentation
    train_dataset.transform = get_adaptive_augmentation(epoch, NUM_EPOCHS)
    
    # Update adaptive focal loss gamma
    criterion_cls.update_gamma(epoch, NUM_EPOCHS)
    
    progress = tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}", leave=False)
    for batch_idx, (images, lane_tensor, lane_exists_target, road_types) in enumerate(progress):
        images = images.to(device, non_blocking=True)
        lane_tensor = lane_tensor.to(device, non_blocking=True)
        road_types = road_types.to(device, non_blocking=True)

        labels = create_lane_labels_from_points(lane_tensor, GRIDDING_NUM, IMG_HEIGHT).to(device)
        
        # Apply mixup/cutmix augmentation
        if USE_MIXUP and random.random() < 0.3:
            images, labels_a, labels_b, lam = mixup_data(images, labels, MIXUP_ALPHA)
            use_mixup = True
        elif USE_CUTMIX and random.random() < CUTMIX_PROB:
            images, labels_a, labels_b, lam = cutmix_data(images, labels, CUTMIX_ALPHA)
            use_mixup = True
        else:
            use_mixup = False
        
        # Mixed precision forward pass
        with torch.amp.autocast('cuda') if scaler else nullcontext():
            lane_preds, lane_exists = model(images, road_types)

            # Använd förbättrad loss-funktion
            if use_mixup:
                # För mixup, använd gamla loss (enklare)
                # Ensure batch size consistency for mixup
                batch_size = lane_preds.size(0)
                
                # Ensure labels_a and labels_b have the same batch size as lane_preds
                if labels_a.size(0) != batch_size:
                    labels_a = labels_a[:batch_size]
                if labels_b.size(0) != batch_size:
                    labels_b = labels_b[:batch_size]
                
                loss_cls_a = criterion_cls(lane_preds.view(-1, GRIDDING_NUM + 1), labels_a.view(-1))
                loss_cls_b = criterion_cls(lane_preds.view(-1, GRIDDING_NUM + 1), labels_b.view(-1))
                loss_cls = lam * loss_cls_a + (1 - lam) * loss_cls_b
                
                # Lane existence targets for mixup
                exist_targets_a = torch.any(labels_a != GRIDDING_NUM, dim=2).float()
                exist_targets_b = torch.any(labels_b != GRIDDING_NUM, dim=2).float()
                loss_exist_a = criterion_exist(lane_exists, exist_targets_a)
                loss_exist_b = criterion_exist(lane_exists, exist_targets_b)
                loss_exist = lam * loss_exist_a + (1 - lam) * loss_exist_b
                
                # Total loss för mixup
                loss = loss_cls + 0.4 * loss_exist
                loss_dict = {'focal_loss': loss_cls.item(), 'exist_loss': loss_exist.item()}
            else:
                # Använd förbättrad loss-funktion
                exist_targets = torch.any(labels != GRIDDING_NUM, dim=2).float()
                loss, loss_dict = enhanced_loss_fn(lane_preds, labels, lane_exists, exist_targets)
                
                # Extrahera loss_cls för kompatibilitet
                loss_cls = loss_dict.get('focal_loss', loss.item())
                loss_exist = loss_dict.get('exist_loss', 0.0)
                
                # Loss är redan beräknat av enhanced_loss_fn, ingen ytterligare beräkning behövs
        
        optimizer.zero_grad()
        
        # Mixed precision backward pass
        if scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            optimizer.step()

        # Update EMA after optimizer step
        if ema_model is not None:
            ema_model.update(model)

        with torch.no_grad():
            preds = torch.argmax(lane_preds, dim=-1)
            # För mixup, använd bara den första labeln för metrics
            eval_labels = labels_a if use_mixup else labels
            acc, miou, lane_ious = calculate_iou(preds, eval_labels, GRIDDING_NUM, NUM_LANES)
            for i in range(NUM_LANES):
                epoch_lane_ious[i] += lane_ious[i]

        epoch_acc += acc
        epoch_miou += miou
        total_loss += loss.item()
        progress.set_postfix(loss=loss.item(), acc=acc, miou=miou)

    avg_loss = total_loss / len(train_loader)
    avg_acc = epoch_acc / len(train_loader)
    avg_miou = epoch_miou / len(train_loader)
    avg_lane_ious = [total_iou / len(train_loader) for total_iou in epoch_lane_ious]

    scheduler.step()

    # --- Validation ---
    model.eval()
    val_loss = 0
    val_acc = 0
    val_miou = 0
    val_lane_ious = [0 for _ in range(NUM_LANES)]
    num_val_batches = 0

    # ✅ Initiera per-road_type metrics
    val_metrics_by_type = defaultdict(lambda: {
        "loss": 0.0,
        "acc": 0.0,
        "miou": 0.0,
        "lane_ious": [0.0 for _ in range(NUM_LANES)],
        "count": 0
    })

    # ✅ Mappning om du har strängar i stället för index
    road_type_to_name = {
        0: "motorway_70",
        1: "motorway_100",
        2: "rural",
        3: "urban",
        4: "residential",
        5: "city",
        6: "unknown"
    }

    with torch.no_grad():
        for images, lane_tensor, lane_exists_target, road_types in val_loader:
            images = images.to(device)
            lane_tensor = lane_tensor.to(device)
            road_types = road_types.to(device)

            labels = create_lane_labels_from_points(lane_tensor, GRIDDING_NUM, IMG_HEIGHT).to(device)
            lane_preds, lane_exists = model(images, road_types)

            # Använd förbättrad loss-funktion även för validering
            exist_targets = torch.any(labels != GRIDDING_NUM, dim=2).float()
            try:
                loss, loss_dict = enhanced_loss_fn(lane_preds, labels, lane_exists, exist_targets)
                loss_cls = loss_dict.get('focal_loss', loss.item())
                loss_exist = loss_dict.get('exist_loss', 0.0)
            except:
                # Fallback till standard loss om enhanced loss failar
                alpha = 0.4  # Samma som i träningsloopen
                loss_cls = criterion_cls(lane_preds.view(-1, GRIDDING_NUM + 1), labels.view(-1))
                loss_exist = criterion_exist(lane_exists, exist_targets)
                loss = loss_cls + alpha * loss_exist

            preds = torch.argmax(lane_preds, dim=-1)
            acc, miou, lane_ious_val = calculate_iou(preds, labels, GRIDDING_NUM, NUM_LANES)

            batch_size = images.size(0)
            for i in range(batch_size):
                rtype = int(road_types[i].item())
                val_metrics_by_type[rtype]["loss"] += loss.item() / batch_size
                val_metrics_by_type[rtype]["acc"] += acc / batch_size
                val_metrics_by_type[rtype]["miou"] += miou / batch_size
                for lane_idx in range(NUM_LANES):
                    val_metrics_by_type[rtype]["lane_ious"][lane_idx] += lane_ious_val[lane_idx] / batch_size
                val_metrics_by_type[rtype]["count"] += 1

            val_loss += loss.item()
            val_acc += acc
            val_miou += miou
            for i in range(NUM_LANES):
                val_lane_ious[i] += lane_ious_val[i]
            num_val_batches += 1

    val_loss /= num_val_batches
    val_acc /= num_val_batches
    val_miou /= num_val_batches
    val_lane_ious = [x / num_val_batches for x in val_lane_ious]

    if not resume or epoch >= freeze_backbone_until:
        scheduler.step()
        # Använd plateau scheduler för aggressiv LR reduction vid plateau
        plateau_scheduler.step(val_miou)  # Mät på validation mIoU
    else:
        print(f"[Epoch {epoch+1}] Resumed training, skipping scheduler step")

    # --- Logga resultat ---
    print(f"Learning rate (backbone): {optimizer.param_groups[0]['lr']:.2e}")
    print(f"Learning rate (head):     {optimizer.param_groups[1]['lr']:.2e}")

    print(f"Epoch {epoch+1}, Loss: {avg_loss:.4f}, Accuracy: {avg_acc:.4f}, mIoU: {avg_miou:.4f}")
    print(f"VAL   {epoch+1}: Loss: {val_loss:.4f}, Accuracy: {val_acc:.4f}, mIoU: {val_miou:.4f}")
    print("\n📊 Valideringsresultat per road_type:")
    for rtype, metrics in val_metrics_by_type.items():
        count = metrics["count"]
        if count == 0:
            continue
        avg_loss = metrics["loss"] / count
        avg_acc = metrics["acc"] / count
        avg_miou = metrics["miou"] / count
        avg_lane_ious = [x / count for x in metrics["lane_ious"]]
        name = road_type_to_name.get(rtype, str(rtype))
        print(f"  ➤ road_type '{name}':")
        print(f"     Loss={avg_loss:.4f}, Acc={avg_acc:.4f}, mIoU={avg_miou:.4f}, Lane IoUs={avg_lane_ious}")
        # 🔸 Logga till TensorBoard per road_type
        try:
            writer.add_scalar(f"ValPerType/{name}_loss", avg_loss, epoch + 1)
            writer.add_scalar(f"ValPerType/{name}_acc", avg_acc, epoch + 1)
            writer.add_scalar(f"ValPerType/{name}_miou", avg_miou, epoch + 1)
            for i, lane_iou in enumerate(avg_lane_ious):
                writer.add_scalar(f"ValPerType/{name}_Lane{i+1}_iou", lane_iou, epoch + 1)
        except Exception as e:
            print(f"⚠️ Warning: Could not log road_type metrics: {e}")

    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_loss": best_loss,
        "best_miou": best_miou,
        "patience_counter": patience_counter
    }, f"checkpoints/motorway100_epoch{epoch+1}.pth")
    
    # Ta bort gamla checkpoints för att spara diskutrymme (behåll bara senaste 3)
    if epoch > 2:
        old_checkpoint = f"checkpoints/motorway100_epoch{epoch-2}.pth"
        if os.path.exists(old_checkpoint):
            os.remove(old_checkpoint)

    # Lägg till metrics till moving average validator
    moving_avg_validator.add_metrics(val_miou, val_loss)
    
    # Early stopping check med moving average för stabilitet
    avg_miou, avg_loss = moving_avg_validator.get_smoothed_metrics()
    
    if avg_miou is not None:
        print(f"📊 Glidande medel (senaste {len(moving_avg_validator.miou_history)} epochs): mIoU={avg_miou:.4f}, Loss={avg_loss:.4f}")
        
        # Använd moving average för beslut om att spara modell
        if moving_avg_validator.should_update_best(best_miou, threshold=EARLY_STOP_DELTA):
            best_miou = avg_miou  # Uppdatera med glidande medelvärde
            patience_counter = 0
            # Save both regular model and EMA model
            model_to_save = ema_model.module if ema_model is not None else model
            torch.save(model_to_save.state_dict(), f"checkpoints/motorway100_best_miou.pth")
            torch.save(model_to_save.state_dict(), f"checkpoints/motorway100_best_miou_epoch{epoch+1}.pth")
            if ema_model is not None:
                torch.save(model.state_dict(), f"checkpoints/motorway100_best_miou_raw.pth")
            print(f"✅ Ny bästa mIoU (moving avg) för motorway_100: {best_miou:.4f} {'(EMA)' if ema_model else ''}")
        else:
            patience_counter += 1
            print(f"Ingen förbättring i mIoU (moving avg). Patience: {patience_counter}/{patience}")
            
            if patience_counter >= patience:
                print(f"🛑 Early stopping efter {patience} epochs utan förbättring (moving avg)")
                early_stop = True
    else:
        # Fallback till standard logik för första epochs
        if val_miou > best_miou:
            best_miou = val_miou
            patience_counter = 0
            model_to_save = ema_model.module if ema_model is not None else model
            torch.save(model_to_save.state_dict(), f"checkpoints/motorway100_best_miou.pth")
            torch.save(model_to_save.state_dict(), f"checkpoints/motorway100_best_miou_epoch{epoch+1}.pth")
            if ema_model is not None:
                torch.save(model.state_dict(), f"checkpoints/motorway100_best_miou_raw.pth")
            print(f"✅ Ny bästa mIoU för motorway_100: {best_miou:.4f} {'(EMA)' if ema_model else ''} (warmup mode)")
        else:
            print(f"Warmup mode - inte tillräckligt med epochs för moving average än")

    # Spara best model separat för inference
    if val_loss < best_loss:
        best_loss = val_loss
        model_to_save = ema_model.module if ema_model is not None else model
        torch.save(model_to_save.state_dict(), f"checkpoints/motorway100_best_loss.pth")
        torch.save(model_to_save.state_dict(), f"checkpoints/motorway100_best_loss_epoch{epoch+1}.pth")
        if ema_model is not None:
            torch.save(model.state_dict(), f"checkpoints/motorway100_best_loss_raw.pth")
        print(f"✅ Sparar motorway100_best_loss.pth (val_loss={best_loss:.4f}) {'(EMA)' if ema_model else ''}")

    # --- TensorBoard logging ---
    # Helper function to safely log scalars
    def safe_log_scalar(name, value, step):
        if value is not None and not (isinstance(value, float) and (math.isnan(value) or math.isinf(value))):
            try:
                writer.add_scalar(name, float(value), step)
            except Exception as e:
                print(f"⚠️ Warning: Could not log {name}: {e}")
    
    safe_log_scalar("Loss/train", avg_loss, epoch + 1)
    safe_log_scalar("Loss/val", val_loss, epoch + 1)
    safe_log_scalar("Accuracy/train", avg_acc, epoch + 1)
    safe_log_scalar("Accuracy/val", val_acc, epoch + 1)
    safe_log_scalar("mIoU/train", avg_miou, epoch + 1)
    safe_log_scalar("mIoU/val", val_miou, epoch + 1)
    
    for i, (lane_iou_train, lane_iou_val) in enumerate(zip(avg_lane_ious, val_lane_ious)):
        safe_log_scalar(f"LaneIoU/Lane{i+1}_train", lane_iou_train, epoch + 1)
        safe_log_scalar(f"LaneIoU/Lane{i+1}_val", lane_iou_val, epoch + 1)
    
    current_lr = optimizer.param_groups[0]['lr']
    safe_log_scalar("LR", current_lr, epoch + 1)
    
    # Safely log loss components
    loss_exist_val = loss_exist.item() if hasattr(loss_exist, 'item') else loss_exist
    loss_cls_val = loss_cls.item() if hasattr(loss_cls, 'item') else loss_cls
    safe_log_scalar("Loss/existence", loss_exist_val, epoch + 1)
    safe_log_scalar("Loss/classification", loss_cls_val, epoch + 1)
    
    # Logga enhanced loss komponenter om tillgängliga
    if 'loss_dict' in locals() and loss_dict:
        for loss_name, loss_value in loss_dict.items():
            if loss_name not in ['focal_loss', 'exist_loss']:  # Undvik dubblett
                safe_log_scalar(f"EnhancedLoss/{loss_name}", loss_value, epoch + 1)

    with open(csv_path, mode='a', newline='') as f:
        writer_csv = csv.writer(f)
        row = (
            [epoch + 1, avg_loss, avg_acc, avg_miou] +
            avg_lane_ious +
            [val_loss, val_acc, val_miou] +
            val_lane_ious
        )
        writer_csv.writerow(row)

    # --- Enhanced Sample Predictions with Comprehensive Analysis ---
    model.eval()
    with torch.no_grad():
        val_batches = list(val_loader)
        random_batch = random.choice(val_batches)
        images, lane_tensor, lane_exist_tensor, road_types = random_batch
        images = images.to(device)
        road_types = road_types.to(device)
        lane_preds, lane_exists_pred = model(images, road_types)
        preds = torch.argmax(lane_preds, dim=-1)
        
        # Convert to labels and probabilities
        labels = create_lane_labels_from_points(lane_tensor, GRIDDING_NUM, IMG_HEIGHT)
        lane_probs = torch.softmax(lane_preds, dim=-1)
        
        # --- 🎨 FÖRBÄTTRAD VISUALISERING UTAN ROW_ANCHORS ---
        # Move to CPU for visualization
        images = images.cpu()
        preds = preds.cpu()
        labels = labels.cpu()
        lane_probs = lane_probs.cpu()
        road_types = road_types.cpu()
        
        if epoch % ENHANCED_VIS_FREQ == 0:
            print(f"\n🎨 Skapar förbättrade visualiseringar (Epoch {epoch+1})...")
            visualize_lanes_improved(
                images, lane_tensor, preds, lane_exists_pred, lane_exist_tensor,
                epoch + 1, save_path="predictions/motorway100_improved",
                griding_num=GRIDDING_NUM, img_width=IMG_WIDTH, img_height=IMG_HEIGHT
            )
    
    # --- Save checkpoint ---
    os.makedirs("checkpoints", exist_ok=True)

# Moving average validation för stabilare early stopping med små val-sets
class MovingAverageValidator:
    def __init__(self, window_size=3):
        self.window_size = window_size
        self.metrics_history = []
    
    def update(self, miou):
        self.metrics_history.append(miou)
        if len(self.metrics_history) > self.window_size:
            self.metrics_history.pop(0)
    
    def get_average_miou(self):
        if not self.metrics_history:
            return 0.0
        return sum(self.metrics_history) / len(self.metrics_history)
    
    def is_improving(self, threshold=0.001):
        if len(self.metrics_history) < 2:
            return True
        return self.metrics_history[-1] > self.metrics_history[-2] + threshold

# Initialize moving average validator
val_averager = MovingAverageValidator(window_size=3)
'''