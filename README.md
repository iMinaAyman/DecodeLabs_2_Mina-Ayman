# 🌸 Iris Flower Classification — ML Model Comparison

> **DecodeLabs Internship Project 2 · Artificial Intelligence**
> Author: Mina Ayman Kamal

A comprehensive machine learning pipeline that benchmarks four classifiers — **KNN, Decision Tree, Logistic Regression, and SVM** — on an augmented Iris dataset of 1,500 samples, with full evaluation across accuracy, precision, recall, F1, and 10-fold cross-validation.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Models](#models)
- [Results](#results)
- [Visualizations](#visualizations)
- [Project Structure](#project-structure)
- [Setup & Usage](#setup--usage)
- [Key Findings](#key-findings)

---

## Overview

This project implements an end-to-end ML workflow:

1. **Data Augmentation** — The 150-sample Iris dataset is expanded 10× to 1,500 balanced samples via bootstrapped resampling with Gaussian noise (σ = 0.05), simulating real-world measurement variation.
2. **Preprocessing** — Stratified 80/20 train-test split; StandardScaler fit exclusively on training data to prevent leakage.
3. **Training & Evaluation** — Four classifiers trained and evaluated with per-class classification reports plus 10-fold stratified cross-validation.
4. **Visualization** — Three publication-ready plots: confusion matrices, metric bar charts, and CV score box plots.

---

## Dataset

| Property | Value |
|---|---|
| Source | `sklearn.datasets.load_iris` |
| Original Samples | 150 |
| Augmented Samples | **1,500** |
| Features | 4 (sepal length/width, petal length/width) |
| Classes | Setosa · Versicolor · Virginica |
| Class Balance (augmented) | Setosa: 520 · Versicolor: 462 · Virginica: 518 |
| Train Split | 1,200 samples (80%) |
| Test Split | 300 samples (20%) |

**Augmentation strategy:** 9 bootstrap resamples of the original data, each perturbed with independent Gaussian noise (`mean=0, std=0.05`), concatenated with the original → 1,500 samples. Class stratification preserved throughout.

---

## Models

| Model | Key Hyperparameters |
|---|---|
| K-Nearest Neighbors | `k=7`, uniform weights, Minkowski distance |
| Decision Tree | `max_depth=5`, Gini criterion |
| Logistic Regression | `solver=lbfgs`, `max_iter=1000` |
| Support Vector Machine | RBF kernel, `C=1.0`, `gamma=scale` |

All models trained on StandardScaler-normalized features. Cross-validation uses `StratifiedKFold(n_splits=10, shuffle=True)`.

---

## Results

### Test Set Metrics

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---|---|---|---|
| **KNN** ⭐ | **0.9967** | **0.9967** | **0.9967** | **0.9967** |
| Logistic Regression | 0.9867 | 0.9872 | 0.9867 | 0.9866 |
| Decision Tree | 0.9833 | 0.9834 | 0.9833 | 0.9833 |
| SVM | 0.9833 | 0.9841 | 0.9833 | 0.9833 |

### 10-Fold Cross-Validation

| Model | CV Mean | CV Std |
|---|---|---|
| **KNN** ⭐ | **0.9980** | 0.0060 |
| Decision Tree | 0.9840 | 0.0095 |
| Logistic Regression | 0.9820 | 0.0073 |
| SVM | 0.9813 | 0.0058 |

> ⭐ **KNN (k=7) is the best-performing model** by both F1 score (0.9967) and cross-validation mean accuracy (0.9980), with the second-lowest variance — indicating strong generalization.

---

## Visualizations

Three plots are generated and saved automatically:

| File | Description |
|---|---|
| `confusion_matrices.png` | 2×2 grid of per-model confusion matrices with class labels |
| `metric_comparison.png` | Grouped bar chart comparing Accuracy, Precision, Recall, F1 across all models |
| `cv_boxplot.png` | Box plot of 10-fold CV score distributions with individual fold points overlaid |

---

## Project Structure

```
.
├── main.py                   # Full pipeline: augmentation → training → evaluation → plots
├── confusion_matrices.png    # Output: confusion matrix grid
├── metric_comparison.png     # Output: test metric comparison
├── cv_boxplot.png            # Output: cross-validation distributions
└── README.md
```

---

## Setup & Usage

### Prerequisites

```bash
pip install numpy scikit-learn matplotlib
```

### Run

```bash
python main.py
```

The script will:
- Print a full evaluation report to stdout (metrics + classification reports + summary table)
- Save three `.png` plots to the working directory

### Requirements

| Package | Version |
|---|---|
| Python | ≥ 3.8 |
| scikit-learn | ≥ 1.0 |
| numpy | ≥ 1.21 |
| matplotlib | ≥ 3.4 |

---

## Key Findings

- **KNN dominates** across all metrics on both the test set and cross-validation, achieving near-perfect classification (99.67% accuracy).
- **Setosa is perfectly classified** by every model (1.0000 F1) — its feature distributions are clearly separable from the other two classes.
- **Versicolor vs. Virginica** is the harder boundary: all models show their only misclassifications between these two classes, consistent with the known overlap in the original Iris dataset.
- **SVM shows the lowest CV variance** (±0.0058), making it the most stable model despite slightly lower mean accuracy — a useful property in production settings requiring predictable performance.
- **Data augmentation via noisy bootstrapping** effectively scaled the dataset 10× while preserving class structure, demonstrating a simple but practical augmentation strategy for small tabular datasets.

---

*DecodeLabs Internship · Project 2 — Artificial Intelligence*
