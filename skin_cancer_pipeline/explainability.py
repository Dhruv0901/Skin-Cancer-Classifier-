from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .config import PipelineConfig
from .data import build_transforms
from .trainer import load_model_from_checkpoint
from .utils import ensure_directory, get_device


class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self.forward_handle = target_layer.register_forward_hook(self._save_activations)
        self.backward_handle = target_layer.register_full_backward_hook(self._save_gradients)

    def _save_activations(
        self, module: torch.nn.Module, inputs: tuple[torch.Tensor], output: torch.Tensor
    ) -> None:
        self.activations = output.detach()

    def _save_gradients(
        self,
        module: torch.nn.Module,
        grad_input: tuple[torch.Tensor | None, ...],
        grad_output: tuple[torch.Tensor, ...],
    ) -> None:
        self.gradients = grad_output[0].detach()

    def generate(self, x: torch.Tensor) -> tuple[np.ndarray, int, float]:
        self.model.eval()
        self.model.zero_grad()
        output = self.model(x)
        class_idx = output.argmax(dim=1).item()
        score = output[:, class_idx]
        score.backward(retain_graph=True)

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations or gradients.")

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze().detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        probs = torch.softmax(output, dim=1)
        pred_prob = probs[0, class_idx].item()
        return cam, class_idx, pred_prob


def create_explanation(
    image_path: Path,
    output_path: Path,
    config: PipelineConfig,
) -> Path:
    ensure_directory(output_path.parent)
    device = get_device()
    transform = build_transforms(config)
    model = load_model_from_checkpoint(config.checkpoint_path, len(config.label_map)).to(device)
    gradcam = GradCAM(model, model.base.layer4[-1].conv2)

    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)
    cam, pred_idx, confidence = gradcam.generate(tensor)

    original = denormalize_image(tensor, config)
    overlay = overlay_cam_on_image(original, cam)
    idx_to_label = {idx: label for label, idx in config.label_map.items()}

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].imshow(original)
    axes[0].set_title("Original")
    axes[0].axis("off")

    axes[1].imshow(overlay)
    axes[1].set_title(f"{idx_to_label[pred_idx]} ({confidence:.2f})")
    axes[1].axis("off")

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def denormalize_image(tensor: torch.Tensor, config: PipelineConfig) -> np.ndarray:
    if tensor.dim() == 4:
        tensor = tensor[0]
    image = tensor.detach().cpu().permute(1, 2, 0).numpy()
    image = image * np.array(config.std) + np.array(config.mean)
    return np.clip(image, 0, 1)


def overlay_cam_on_image(image: np.ndarray, cam: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    heatmap = plt.get_cmap("jet")(cam)[..., :3]
    return np.clip((1 - alpha) * image + alpha * heatmap, 0, 1)
