# Skin Cancer Classifier Pipeline

This repository is a production-style deep learning project for classifying dermoscopic images as benign or malignant using ResNet18. The pipeline covers data loading, preprocessing, augmentation, model training, evaluation, and saved-checkpoint inference. It also includes Grad-CAM explainability so predictions can be visualized and interpreted more clearly. The project is organized into modular components with a CLI for training, evaluation, prediction, and explanation generation.



# Performance 

<img width="807" height="3990" alt="output" src="https://github.com/user-attachments/assets/e54196d6-7c5e-4b56-ab5b-c67e4957ba0a" />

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
