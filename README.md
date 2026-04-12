# Skin Cancer Classifier Pipeline

This repository now exposes the notebook workflow as a production-style Python pipeline.

## Commands

Train the model:

```bash
python main.py train --epochs 5 --batch-size 32
```

Evaluate the saved checkpoint:

```bash
python main.py evaluate
```

Predict one image:

```bash
python main.py predict --image ISIC-images/ISIC_0024306.jpg
```

Generate a Grad-CAM explanation:

```bash
python main.py explain --image ISIC-images/ISIC_0024306.jpg --output artifacts/gradcam.png
```

## Structure

- `skin_cancer_pipeline/config.py`: central runtime configuration
- `skin_cancer_pipeline/data.py`: metadata loading, filtering, split creation, datasets, dataloaders
- `skin_cancer_pipeline/model.py`: ResNet18 classifier
- `skin_cancer_pipeline/trainer.py`: training loop, evaluation, checkpointing
- `skin_cancer_pipeline/inference.py`: single-image prediction
- `skin_cancer_pipeline/explainability.py`: Grad-CAM generation
- `skin_cancer_pipeline/cli.py`: command-line interface

Artifacts are written to `artifacts/` by default.
