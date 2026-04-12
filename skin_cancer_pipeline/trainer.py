from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from .config import PipelineConfig
from .data import create_dataloaders
from .model import build_model
from .utils import ensure_directory, get_device, save_json, set_seed


def train_model(config: PipelineConfig) -> dict[str, float]:
    set_seed(config.random_state)
    ensure_directory(config.artifacts_dir)
    bundle = create_dataloaders(config)
    device = get_device()

    model = build_model(num_classes=len(config.label_map)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    best_f1 = -1.0
    history: list[dict[str, float]] = []

    for epoch in range(1, config.epochs + 1):
        train_loss = _run_epoch(
            model=model,
            loader=bundle.train_loader,
            device=device,
            criterion=criterion,
            optimizer=optimizer,
            training=True,
        )
        metrics = evaluate_model(
            model=model,
            loader=bundle.val_loader,
            device=device,
            label_names=list(config.label_map.keys()),
        )
        metrics["train_loss"] = train_loss
        metrics["epoch"] = epoch
        history.append(metrics)

        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": asdict(config),
                    "label_map": config.label_map,
                },
                config.checkpoint_path,
            )

        print(
            f"Epoch {epoch}/{config.epochs} "
            f"- train_loss={train_loss:.4f} "
            f"- val_loss={metrics['loss']:.4f} "
            f"- val_acc={metrics['accuracy']:.4f} "
            f"- val_f1={metrics['f1']:.4f}"
        )

    final_metrics = history[-1].copy()
    save_json(config.artifacts_dir / "training_history.json", {"history": history})
    save_json(
        config.artifacts_dir / "last_metrics.json",
        {k: v for k, v in final_metrics.items() if isinstance(v, (int, float, str))},
    )
    return final_metrics


def evaluate_checkpoint(config: PipelineConfig) -> dict[str, float]:
    bundle = create_dataloaders(config)
    model = load_model_from_checkpoint(config.checkpoint_path, len(config.label_map))
    device = get_device()
    model.to(device)
    metrics = evaluate_model(
        model=model,
        loader=bundle.val_loader,
        device=device,
        label_names=list(config.label_map.keys()),
    )
    print(_format_metrics(metrics))
    return metrics


def load_model_from_checkpoint(checkpoint_path: Path, num_classes: int) -> torch.nn.Module:
    model = build_model(num_classes=num_classes)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def evaluate_model(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    label_names: list[str],
) -> dict[str, float]:
    criterion = nn.CrossEntropyLoss()
    model.eval()
    losses: list[float] = []
    predictions: list[int] = []
    targets: list[int] = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)

            losses.append(loss.item())
            predictions.extend(torch.argmax(logits, dim=1).cpu().tolist())
            targets.extend(labels.cpu().tolist())

    metrics = {
        "loss": float(np.mean(losses)),
        "accuracy": float(accuracy_score(targets, predictions)),
        "f1": float(f1_score(targets, predictions, average="weighted")),
        "report": classification_report(
            targets,
            predictions,
            target_names=label_names,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(targets, predictions).tolist(),
    }
    return metrics


def _run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    training: bool,
) -> float:
    if training:
        model.train()
    running_loss = 0.0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        if training:
            loss.backward()
            optimizer.step()
        running_loss += loss.item()

    return running_loss / max(len(loader), 1)


def _format_metrics(metrics: dict[str, float]) -> str:
    return (
        f"loss={metrics['loss']:.4f}\n"
        f"accuracy={metrics['accuracy']:.4f}\n"
        f"f1={metrics['f1']:.4f}\n"
        f"confusion_matrix={metrics['confusion_matrix']}\n\n"
        f"{metrics['report']}"
    )
