from __future__ import annotations

import argparse
from pathlib import Path

from .config import PipelineConfig
from .explainability import create_explanation
from .inference import predict_image
from .trainer import evaluate_checkpoint, train_model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Skin cancer classification pipeline")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-dir", default="ISIC-images", help="Directory containing images and metadata.csv")
    common.add_argument("--artifacts-dir", default="artifacts", help="Directory for checkpoints and metrics")
    common.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    common.add_argument("--batch-size", type=int, default=32, help="Batch size")
    common.add_argument("--learning-rate", type=float, default=1e-3, help="Optimizer learning rate")
    common.add_argument("--num-workers", type=int, default=0, help="DataLoader worker count")

    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser(
        "train",
        parents=[common],
        help="Train the model and save the best checkpoint",
    )
    subparsers.add_parser(
        "evaluate",
        parents=[common],
        help="Evaluate the saved checkpoint on the validation split",
    )

    predict_parser = subparsers.add_parser(
        "predict",
        parents=[common],
        help="Run inference on one image",
    )
    predict_parser.add_argument("--image", required=True, help="Path to the image file")

    explain_parser = subparsers.add_parser(
        "explain",
        parents=[common],
        help="Generate a Grad-CAM visualization for one image",
    )
    explain_parser.add_argument("--image", required=True, help="Path to the image file")
    explain_parser.add_argument(
        "--output",
        default="artifacts/gradcam.png",
        help="Path for the generated explanation image",
    )
    return parser


def build_config(args: argparse.Namespace) -> PipelineConfig:
    return PipelineConfig(
        data_dir=Path(args.data_dir),
        artifacts_dir=Path(args.artifacts_dir),
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        num_workers=args.num_workers,
    )


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    config = build_config(args)

    if args.command == "train":
        train_model(config)
        return

    if args.command == "evaluate":
        evaluate_checkpoint(config)
        return

    if args.command == "predict":
        result = predict_image(Path(args.image), config)
        print(result)
        return

    if args.command == "explain":
        output_path = create_explanation(Path(args.image), Path(args.output), config)
        print(f"Saved Grad-CAM visualization to {output_path}")
        return

    raise ValueError(f"Unsupported command: {args.command}")
