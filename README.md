# 🧬 Embryo Development Stage Classification

A deep learning pipeline for classifying human embryo development stages from time-lapse microscopy images using multiple CNN architectures with a custom ordinal-aware loss function.

---

## 📌 Problem Statement

Embryo development follows a strict **biological sequence** of 15 ordered stages — from the first polar body extrusion (`tPB2`) through to the hatching blastocyst (`tEB`). The goal is to automatically classify each frame of a time-lapse video into one of these 15 stages.

This is a challenging problem because:
- The classes are **ordered** (not independent)
- The dataset is **class-imbalanced** (early stages have fewer frames)
- Images are visually **subtle** between adjacent stages

---

## 🗂️ Dataset

- **Source**: Embryo Dataset (Kaggle — `abhishekbuddiga06/embryo-dataset`)
- **Structure**: Time-lapse images per embryo + CSV annotation files with phase start/end frames
- **Sampling**: Every 20th frame sampled per phase per embryo
- **Total samples**: ~19,000 frames across all embryos
- **Used for training**: 5,000 train / 2,000 val / 2,000 test (sampled for compute efficiency)

### Class Labels (15 Stages)

| Index | Phase | Description |
|-------|-------|-------------|
| 0 | tPB2 | Second polar body extrusion |
| 1 | tPNa | Pronuclei appearing |
| 2 | tPNf | Pronuclei fading |
| 3 | t2 | 2-cell stage |
| 4 | t3 | 3-cell stage |
| 5 | t4 | 4-cell stage |
| 6 | t5 | 5-cell stage |
| 7 | t6 | 6-cell stage |
| 8 | t7 | 7-cell stage |
| 9 | t8 | 8-cell stage |
| 10 | t9+ | 9+ cell stage |
| 11 | tM | Morula |
| 12 | tSB | Start of blastulation |
| 13 | tB | Blastocyst |
| 14 | tEB | Expanded blastocyst |

> ⚠️ `tHB` (Hatching Blastocyst) was excluded as it had no samples after frame sampling.

---

## ⚙️ Data Preprocessing

- **Train/Val/Test split**: 70/15/15 split at the **embryo level** (not frame level) to prevent data leakage
- **Augmentation (train only)**: Random horizontal flip, random rotation (±10°)
- **Transforms**: CenterCrop to 224×224 (299×299 for Inception), normalization with mean/std = 0.5
- **Class imbalance**: Handled using `sklearn.utils.class_weight.compute_class_weight('balanced')`

---

## 🏗️ Model Architectures

All models use **ImageNet pretrained weights** with the final classification layer replaced for 15 classes.

| Model | Backbone | Final Layer Changed | Input Size |
|-------|----------|-------------------|------------|
| MobileNetV2 | Lightweight depthwise separable convolutions | `classifier[1]` → Linear(1280, 15) | 224×224 |
| VGG16 | Deep 16-layer conv network | `classifier[6]` → Linear(4096, 15) | 224×224 |
| VGG19 | Deep 19-layer conv network | `classifier[6]` → Linear(4096, 15) | 224×224 |
| InceptionV3 | Multi-scale parallel convolutions | `fc` + `AuxLogits.fc` → Linear(*, 15) | 299×299 |

---

## 📉 Custom Loss Function

A custom loss combining **CrossEntropy** and **Ordinal Loss** was designed to exploit the ordered nature of embryo stages.

$$\mathcal{L} = \mathcal{L}_{CE} + 0.3 \times \mathcal{L}_{ord}$$

### Properties

**1. Non-Negativity**
Both terms are always ≥ 0:
- $\mathcal{L}_{CE} = -\log(\hat{p}_c) \geq 0$ since $\hat{p}_c \in [0,1]$
- $\mathcal{L}_{ord} = (y_i - \hat{s}_i)^2 \geq 0$ as a squared term

**2. Class Imbalance Handling**
Weighted CrossEntropy is used where rarer classes receive higher weights:
$$\mathcal{L}_{CE} = -\sum_{c=0}^{14} w_c \cdot y_c \log(\hat{p}_c)$$

**3. Ordinal Penalty**
Instead of treating all misclassifications equally, the ordinal loss penalizes large stage jumps more heavily using a soft predicted stage:
$$\hat{s}_i = \sum_{c=0}^{14} c \cdot \hat{p}_c, \quad \mathcal{L}_{ord} = \frac{1}{N}\sum_{i=1}^{N}(y_i - \hat{s}_i)^2$$

**4. Differentiability**
Both components are fully differentiable — gradients flow through `log(softmax)` for CE and through the linear weighted sum of softmax outputs for the ordinal term. PyTorch's autograd handles backpropagation automatically.

---

## 🏋️ Training Setup

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam (lr=1e-4) |
| Epochs | 3 |
| Batch size | 16 |
| Gradient clipping | 1.0 (baseline models) |
| Label smoothing | 0.1 (baseline models) |
| Device | Tesla T4 GPU |

---

## 📊 Results

| Model | Loss Type | Accuracy | F1 Score (Weighted) |
|-------|-----------|----------|---------------------|
| MobileNetV2 | CE + Ordinal | 0.2715 | 0.2622 |
| VGG16 | CE + Ordinal | 0.2765 | 0.2549 |
| VGG19 | CE + Ordinal | 0.2705 | 0.2541 |
| **MobileNetV2** | **CE Only (Baseline)** | **0.3010** | **0.2868** |
| VGG16 | CE Only (Baseline) | 0.2600 | 0.2569 |
| VGG19 | CE Only (Baseline) | 0.2330 | 0.2144 |
| InceptionV3 | CE + Ordinal | 0.2835 | 0.2770 |

### Key Observations

- **MobileNet baseline** achieved the highest accuracy (30.1%) — likely because it is a lighter model that converges faster in just 3 epochs
- **Custom loss models** performed slightly lower than baselines at 3 epochs — the ordinal regularization requires more training epochs to show its benefit
- **InceptionV3** performed competitively at 28.35% despite the added complexity of auxiliary outputs
- Accuracies in the 23–30% range are reasonable for a **15-class fine-grained medical imaging task** with limited training (5000 samples, 3 epochs)

---

## 🐛 Known Issues & Fixes Applied

| Issue | Cause | Fix Applied |
|-------|-------|-------------|
| `ValueError` in `compute_class_weight` | `tHB` class missing after sampling but `np.arange(16)` used | Removed `tHB` from `PHASES`; added skip guard in `build_dataframe()` |
| `KeyError: 'tHB'` in `build_dataframe` | Annotation CSVs still contain `tHB` rows | Added `if row["phase"] not in label_map: continue` |
| F1 = 0.0000 for all baseline models | Model predicted only class 15 (out-of-range) due to 16-output head | Changed all model outputs from 16 → 15 |
| `RuntimeError: weight tensor shape [16]` | Stale `class_weights` variable in memory | Recomputed weights using `np.unique(train_df["label"])` |

---

## 📁 File Structure

```
├── notebook.ipynb          # Main training notebook
├── README.md               # This file
└── /kaggle/input/
    ├── embryo_dataset/     # Time-lapse images per embryo
    └── embryo_dataset_annotations/  # CSV phase annotation files
```

---

## 🔧 Requirements

```
torch
torchvision
numpy
pandas
scikit-learn
Pillow
tqdm
```

---

## 📝 Notes

- The dataset is split at **embryo level** (not frame level) to ensure no embryo appears in both train and test sets
- All models use pretrained ImageNet weights — fine-tuning the full network
- The ordinal loss weight of `0.3` was chosen to keep it as a regularizer without overriding the classification objective
