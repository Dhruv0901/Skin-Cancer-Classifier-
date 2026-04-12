from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image

from .config import PipelineConfig
from .data import build_transforms
from .trainer import load_model_from_checkpoint
from .utils import get_device


def predict_image(
    image_path: Path,
    config: PipelineConfig,
) -> dict[str, float | str]:
    device = get_device()
    transform = build_transforms(config)
    model = load_model_from_checkpoint(config.checkpoint_path, len(config.label_map)).to(device)

    image = Image.open(image_path).convert("RGB")
    batch = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(batch)
        probabilities = torch.softmax(logits, dim=1)[0].cpu()

    idx_to_label = {idx: label for label, idx in config.label_map.items()}
    predicted_index = int(torch.argmax(probabilities).item())
    return {
        "image_path": str(image_path),
        "predicted_label": idx_to_label[predicted_index],
        "confidence": float(probabilities[predicted_index].item()),
        "probabilities": {
            idx_to_label[index]: float(probabilities[index].item())
            for index in range(len(idx_to_label))
        },
    }
