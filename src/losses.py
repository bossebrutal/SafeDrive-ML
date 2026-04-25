import torch
import torch.nn as nn

class FocalLoss(nn.Module):
    def __init__(self, gamma=2, weight=None, ignore_index=None):
        super().__init__()
        self.gamma = gamma
        self.weight = weight
        self.ignore_index = -100 if ignore_index is None else ignore_index

    def forward(self, inputs, targets):
        ce_loss = nn.functional.cross_entropy(
            inputs, targets, weight=self.weight, ignore_index=self.ignore_index, reduction='none'
        )
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()

class ConfidenceAwareFocalLoss(nn.Module):
    def __init__(self, gamma=2, weight=None, ignore_index=None, confidence_penalty=1.5):
        super().__init__()
        self.gamma = gamma
        self.weight = weight
        self.ignore_index = -100 if ignore_index is None else ignore_index
        self.confidence_penalty = confidence_penalty

    def forward(self, inputs, targets):
        ce_loss = nn.functional.cross_entropy(
            inputs, targets, weight=self.weight, ignore_index=self.ignore_index, reduction='none'
        )
        probs = torch.softmax(inputs, dim=-1)
        max_probs = probs.max(dim=-1)[0]
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * (1 + (max_probs * self.confidence_penalty * (1 - pt))) * ce_loss
        return focal_loss.mean()

class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, smoothing=0.1, ignore_index=None, weight=None):
        super().__init__()
        self.smoothing = smoothing
        self.ignore_index = ignore_index
        self.weight = weight

    def forward(self, inputs, targets, mask=None):
        num_classes = inputs.size(-1)
        log_preds = nn.functional.log_softmax(inputs, dim=-1)
        targets_smooth = torch.zeros_like(log_preds)
        targets_smooth.fill_(self.smoothing / (num_classes - 1))
        targets_smooth.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)
        loss = (-targets_smooth * log_preds)
        if self.weight is not None:
            weight = self.weight.unsqueeze(0).expand_as(loss)
            loss = loss * weight
        loss = loss.sum(dim=-1)
        if mask is not None:
            loss = loss * mask.float()
            valid_elements = mask.sum()
            return loss.sum() / valid_elements if valid_elements > 0 else torch.tensor(0.0, device=loss.device, requires_grad=True)
        return loss.mean()