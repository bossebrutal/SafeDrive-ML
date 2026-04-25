import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import (
    mobilenet_v3_small, MobileNet_V3_Small_Weights,
    resnet18, ResNet18_Weights,
    resnet34, ResNet34_Weights,
    resnet50, ResNet50_Weights,
    efficientnet_b0, EfficientNet_B0_Weights
)
from src.dataset_lane import GRIDDING_NUM, NUM_LANES, IMG_HEIGHT, IMG_WIDTH, NUM_ROW_ANCHORS

import math
from src.dataset_lane import GRIDDING_NUM, NUM_LANES, IMG_HEIGHT, IMG_WIDTH, NUM_ROW_ANCHORS
import sys
import os

# Import dropout rate from config if available
try:
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))
    from train import DROPOUT_RATE
except ImportError:
    DROPOUT_RATE = 0.1  # fallback default

class LaneModel(nn.Module):
    def __init__(self, pretrained=True, backbone_name='mobilenet_v3_small'):
        super(LaneModel, self).__init__()

        # Välj backbone
        if backbone_name == 'mobilenet_v3_small':
            self.backbone = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
            self.backbone.classifier = nn.Identity()
            backbone_features = 576
            print("🚀 Using MobileNetV3-Small backbone")
        
        elif backbone_name == 'resnet18':
            self.backbone = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
            self.backbone.fc = nn.Identity()
            backbone_features = 512
            print("🚀 Using ResNet18 backbone")

        elif backbone_name == 'resnet34':
            self.backbone = resnet34(weights=ResNet34_Weights.DEFAULT if pretrained else None)
            self.backbone.fc = nn.Identity()
            backbone_features = 512
            print("🚀 Using ResNet34 backbone")

        elif backbone_name == 'resnet50':
            self.backbone = resnet50(weights=ResNet50_Weights.DEFAULT if pretrained else None)
            self.backbone.fc = nn.Identity()
            backbone_features = 2048  # ResNet50 har större output
            print("🚀 Using ResNet50 backbone")
        
        elif backbone_name == 'efficientnet_b0':
            self.backbone = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT if pretrained else None)
            self.backbone.classifier = nn.Identity()
            backbone_features = 1280
            print("🚀 Using EfficientNet-B0 backbone")

        else:
            raise ValueError(f"❌ Unsupported backbone: {backbone_name}")


        # Feature combiner (no road type)
        self.combiner = nn.Sequential(
            nn.Linear(backbone_features, 256),
            nn.ReLU(inplace=True),
            nn.LayerNorm(256),
            nn.Dropout(DROPOUT_RATE),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.LayerNorm(128),
            nn.Dropout(DROPOUT_RATE)
        )

        # Anchor embedding: each row anchor gets a unique embedding
        self.anchor_embedding = nn.Embedding(NUM_ROW_ANCHORS, 128)


        # Row-anchor classifier head: output [B, NUM_LANES, NUM_ROW_ANCHORS, GRIDDING_NUM+1]
        self.classifier = nn.Sequential(
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, NUM_LANES * (GRIDDING_NUM + 1), kernel_size=1)
        )

        # Lane existence head (optional, can be removed if not needed)
        self.lane_exist_head = nn.Sequential(
            nn.Linear(128, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(DROPOUT_RATE),
            nn.Linear(32, NUM_LANES)
        )
        
        self._initialize_weights()

        print(f"📏 Row-anchor classifier: output shape [B, {NUM_LANES}, {NUM_ROW_ANCHORS}, {GRIDDING_NUM+1}]")

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, 0, 0.1)


    def forward(self, x):
        # Feature extraction med backbone
        features = self.backbone(x)
        # Kombinera features (no road type)
        combined_features = self.combiner(features)  # [B, 128]

        # Anchor embeddings: [NUM_ROW_ANCHORS, 128]
        anchor_ids = torch.arange(NUM_ROW_ANCHORS, device=combined_features.device)
        anchor_embeds = self.anchor_embedding(anchor_ids)  # [NUM_ROW_ANCHORS, 128]

        # Add anchor embedding to features for each anchor
        # combined_features: [B, 128] -> [B, NUM_ROW_ANCHORS, 128]
        combined_features_exp = combined_features.unsqueeze(1).expand(-1, NUM_ROW_ANCHORS, -1)  # [B, NUM_ROW_ANCHORS, 128]
        anchor_embeds_exp = anchor_embeds.unsqueeze(0).expand(combined_features.shape[0], -1, -1)  # [B, NUM_ROW_ANCHORS, 128]
        feat = combined_features_exp + anchor_embeds_exp  # [B, NUM_ROW_ANCHORS, 128]
        feat = feat.permute(0, 2, 1)  # [B, 128, NUM_ROW_ANCHORS]

        out = self.classifier(feat)  # [B, NUM_LANES * (GRIDDING_NUM+1), NUM_ROW_ANCHORS]
        out = out.view(-1, NUM_LANES, GRIDDING_NUM+1, NUM_ROW_ANCHORS)  # [B, NUM_LANES, GRIDDING_NUM+1, NUM_ROW_ANCHORS]
        out = out.permute(0, 1, 3, 2)  # [B, NUM_LANES, NUM_ROW_ANCHORS, GRIDDING_NUM+1]

        # Lane existence prediction (optional)
        lane_exists = self.lane_exist_head(combined_features)

        return out, lane_exists
