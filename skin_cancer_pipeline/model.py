from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


class SkinCancerClassifier(nn.Module):
    def __init__(self, num_classes: int = 2) -> None:
        super().__init__()
        try:
            self.base = resnet18(weights=ResNet18_Weights.DEFAULT)
        except Exception as exc:
            print(f"Falling back to randomly initialized ResNet18 weights: {exc}")
            self.base = resnet18(weights=None)
        self.base.fc = nn.Linear(self.base.fc.in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x)


def build_model(num_classes: int) -> SkinCancerClassifier:
    return SkinCancerClassifier(num_classes=num_classes)
