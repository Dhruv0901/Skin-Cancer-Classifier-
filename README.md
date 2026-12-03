<div align="center">

# Skin Cancer Classifier

**Benign vs malignant classification of dermoscopic images with a fine-tuned ResNet18, explained with Grad-CAM**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![torchvision](https://img.shields.io/badge/torchvision-ResNet18-EE4C2C)
![scikit-learn](https://img.shields.io/badge/scikit--learn-metrics-F7931E?logo=scikitlearn&logoColor=white)
![Grad-CAM](https://img.shields.io/badge/Grad--CAM-explainability-6A5ACD)
![Data](https://img.shields.io/badge/data-ISIC%20%2F%20HAM10000-0A7E8C)

</div>

This project takes **10,015 dermoscopic images** from the ISIC archive (the HAM10000 collection from the Medical University of Vienna) and trains an ImageNet-pretrained **ResNet18** to label each lesion as benign or malignant. The prototype in the notebook was refactored into a modular **PyTorch pipeline** with a command line interface for training, evaluation, single-image prediction and **Grad-CAM** heatmaps that show which parts of an image drove a prediction.

<table>
<tr>
<td align="center"><b>10,015</b><br>dermoscopic images</td>
<td align="center"><b>9,885</b><br>used after dropping 130 indeterminate</td>
<td align="center"><b>81.5% / 18.5%</b><br>benign / malignant</td>
<td align="center"><b>0.81</b><br>best test accuracy (notebook, epoch 1-2)</td>
</tr>
</table>

---

## The data

Every image comes with a row in [`ISIC-images/metadata.csv`](ISIC-images/metadata.csv). The model uses `diagnosis_1` as its label; the finer diagnoses below show what each class is made of.

| Class | Diagnosis | Images |
|:--|:--|--:|
| Benign | Nevus | 6,705 |
| Benign | Pigmented benign keratosis | 1,099 |
| Benign | Vascular lesion | 142 |
| Benign | Dermatofibroma | 115 |
| **Malignant** | Melanoma | 1,113 |
| **Malignant** | Basal cell carcinoma | 514 |
| **Malignant** | Squamous cell carcinoma | 197 |
| *Excluded* | Solar or actinic keratosis (indeterminate) | 130 |

The images cover **7,470 distinct lesions** (some lesions are photographed more than once), patients aged 5 to 85 (median 50), and are split 54% male / 46% female. Images are resized to 224 x 224 and normalised with per-channel mean and standard deviation computed over this dataset rather than ImageNet's defaults.

## Results

The notebook trained the model for five epochs on a Colab GPU with an 80/20 train/test split, one image per step, Adam and a learning rate of 1e-3.

| Epoch | 1 | 2 | 3 | 4 | 5 |
|:--|:-:|:-:|:-:|:-:|:-:|
| Test accuracy | **0.81** | **0.81** | 0.65 | 0.79 | 0.78 |

These numbers need context. Because 81.5% of the images are benign, a model that always answers "Benign" would also score about 0.81. Accuracy alone therefore does not show that the network has learned to find malignant lesions. The refactored pipeline addresses this by reporting weighted F1, a per-class precision and recall report and a confusion matrix, and by keeping the checkpoint with the best validation F1 rather than the last epoch.

## Explainability with Grad-CAM

Grad-CAM takes the gradients flowing into the last convolutional layer of ResNet18 (`layer4[-1].conv2`) and turns them into a heatmap over the input. Red areas had the most influence on the predicted class. The figure below is the notebook's output for 10 randomly drawn test images, each shown with its true label, the prediction and the model's confidence.

<p align="center">
  <img src="assets/gradcam_samples.png" width="100%" alt="Grad-CAM heatmaps for 10 test images: original image and overlay, with true and predicted labels">
</p>

**What the heatmaps show**

- Six of the ten samples are classified correctly, including two of the four malignant lesions.
- In several images the model's attention sits on the image border, on skin away from the lesion or at the edge of the frame, rather than on the lesion itself. That suggests it is partly relying on background cues instead of lesion features.
- The most confident error is a malignant lesion predicted benign at 0.99 confidence, the costliest kind of mistake for a screening tool. Grad-CAM makes this sort of failure easy to spot and is the main reason it is part of the pipeline.

## Pipeline

```mermaid
flowchart LR
    A[(metadata.csv<br/>+ ISIC images)] --> B[data.py<br/>drop indeterminate<br/>stratified 80/20 split]
    B --> C[transforms<br/>resize 224<br/>dataset normalisation]
    C --> D[model.py<br/>ResNet18, ImageNet weights<br/>2-class head]
    D --> E[trainer.py<br/>AdamW, cross-entropy<br/>keep best val F1]
    E --> F[[artifacts/<br/>best_model.pt<br/>training_history.json]]
    F --> G[inference.py<br/>label + probabilities]
    F --> H[explainability.py<br/>Grad-CAM overlay]
```

| Module | Responsibility |
|:--|:--|
| `skin_cancer_pipeline/config.py` | Central runtime configuration (paths, image size, hyperparameters, normalisation stats) |
| `skin_cancer_pipeline/data.py` | Metadata loading, filtering, stratified split, datasets and dataloaders |
| `skin_cancer_pipeline/model.py` | ResNet18 classifier with a two-class head |
| `skin_cancer_pipeline/trainer.py` | Training loop, evaluation metrics, checkpointing |
| `skin_cancer_pipeline/inference.py` | Single-image prediction with class probabilities |
| `skin_cancer_pipeline/explainability.py` | Grad-CAM generation and overlay |
| `skin_cancer_pipeline/cli.py` | Command line interface |

<details>
<summary><b>Default configuration</b> (<code>config.py</code>)</summary>

| Setting | Value |
|:--|:--|
| Image size | 224 x 224 |
| Batch size | 32 |
| Optimiser | AdamW, learning rate 1e-3, weight decay 1e-4 |
| Epochs | 5 |
| Validation split | 20%, stratified on `diagnosis_1` |
| Random seed | 42 |
| Normalisation mean (RGB) | 0.764, 0.546, 0.571 |
| Normalisation std (RGB) | 0.141, 0.153, 0.170 |

</details>

## Repository structure

```
Skin-Cancer-Classifier-/
├── ISIC-images/
│   ├── metadata.csv          # labels and patient metadata for 10,015 images
│   └── licenses/             # CC BY-NC licence for the images
├── skin_cancer_pipeline/     # modular training, inference and Grad-CAM code
├── assets/                   # figures used in this README
├── experiment.ipynb          # original Colab prototype and Grad-CAM exploration
├── main.py                   # CLI entry point
└── requirements.txt
```

## Running it

The repository includes the metadata but not the images. Download the HAM10000 images from the [ISIC archive](https://www.isic-archive.com/) and place the `.jpg` files in `ISIC-images/` next to `metadata.csv`.

```bash
git clone https://github.com/Dhruv0901/Skin-Cancer-Classifier-.git
cd Skin-Cancer-Classifier-
pip install -r requirements.txt

python main.py train --epochs 5 --batch-size 32      # train and save the best checkpoint
python main.py evaluate                              # metrics on the validation split
python main.py predict --image ISIC-images/ISIC_0024306.jpg
python main.py explain --image ISIC-images/ISIC_0024306.jpg --output artifacts/gradcam.png
```

Checkpoints, metrics and Grad-CAM images are written to `artifacts/`. To explore the original experiment instead, open [`experiment.ipynb`](experiment.ipynb).

## Data source

Images and metadata are from the [ISIC Archive](https://www.isic-archive.com/), contributed by the ViDIR Group, Department of Dermatology, Medical University of Vienna, and released under [CC BY-NC](ISIC-images/licenses/CC-BY-NC.txt).

> Tschandl, P., Rosendahl, C. and Kittler, H. (2018). The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. *Scientific Data*, 5, 180161.

## Limitations

- Test accuracy of 0.78 to 0.81 is at or below the 81.5% "always benign" baseline, so the notebook results do not yet show the model beating a trivial classifier. Malignant recall, ROC AUC and the confusion matrix are better measures for this task.
- The split is made per image, not per lesion. Because 10,015 images cover 7,470 lesions, photos of the same lesion can land in both train and test, which tends to inflate scores. Grouping the split by `lesion_id` would give a stricter estimate.
- The classes are imbalanced roughly 4.4 to 1 and training uses unweighted cross-entropy. Class weights or oversampling would push the model to take malignant cases more seriously.
- No data augmentation is applied yet; random flips, rotations and colour jitter are standard for dermoscopy.
- This is a learning project and not a medical device. It must not be used to diagnose skin conditions.
