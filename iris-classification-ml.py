# ============================================================
# DecodeLabs Internship Project 2 - Artificial Intelligence
# Name: Mina Ayman Kamal
# Description: Iris Flower Classification using multiple
#              Machine Learning models on an augmented
#              dataset (1,500 samples) with full evaluation.
# ============================================================

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    StratifiedKFold
)
from sklearn.utils import resample

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay
)


# ============================================================
# Load and Augment Iris Dataset (150 → 1,500 samples)
# ============================================================
# The original Iris dataset has only 150 samples.
# We augment it to 1,500 balanced samples by bootstrapping
# with small Gaussian noise (std=0.05) to simulate real-world
# measurement variation while preserving class structure.

print("=" * 60)
print("  Iris Flower Classification — ML Model Comparison")
print("=" * 60)

iris = load_iris()
X_orig = iris.data       # Shape: (150, 4)
y_orig = iris.target     # Classes: 0=Setosa, 1=Versicolor, 2=Virginica
class_names = iris.target_names
feature_names = iris.feature_names

np.random.seed(42)
X_parts = [X_orig]
y_parts = [y_orig]

# Bootstrap 9 additional copies with small noise → 10x = 1,500 samples
for i in range(9):
    X_boot, y_boot = resample(
        X_orig,
        y_orig,
        random_state=i * 7 + 13
    )
    noise = np.random.normal(loc=0.0, scale=0.05, size=X_boot.shape)
    X_parts.append(X_boot + noise)
    y_parts.append(y_boot)

X = np.vstack(X_parts)
y = np.hstack(y_parts)

print(f"\nDataset: Augmented Iris")
print(f"Total Samples  : {X.shape[0]}")
print(f"Features       : {X.shape[1]}")
print(f"Classes        : {list(class_names)}")
print(f"Class Balance  : {dict(zip(class_names, np.bincount(y)))}")


# ============================================================
# Train / Test Split  (80% / 20%, stratified)
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    shuffle=True,
    stratify=y          # Preserves class ratios in both splits
)

print(f"\nTraining samples : {len(X_train)}")
print(f"Testing  samples : {len(X_test)}")


# ============================================================
# Feature Scaling
# ============================================================
# Fit the scaler ONLY on training data to prevent data leakage.

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# Scaled full dataset used for cross-validation
X_scaled = scaler.fit_transform(X)


# ============================================================
# Define Models
# ============================================================

models = {
    "KNN": KNeighborsClassifier(
        n_neighbors=7,
        weights="uniform",
        metric="minkowski"
    ),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=5,
        criterion="gini",
        random_state=42
    ),
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        solver="lbfgs",
        random_state=42
    ),
    "SVM": SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        random_state=42
    )
}

# Cross-validation strategy: 10-fold stratified
cv_strategy = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)


# ============================================================
# Train, Predict, and Evaluate All Models
# ============================================================

results = {}
predictions = {}

print("\n" + "=" * 60)
print("  Model Evaluation")
print("=" * 60)

for name, model in models.items():

    # --- Train ---
    model.fit(X_train_scaled, y_train)

    # --- Predict ---
    y_pred = model.predict(X_test_scaled)
    predictions[name] = y_pred

    # --- Metrics ---
    acc       = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    recall    = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1        = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    cm        = confusion_matrix(y_test, y_pred)

    # --- Cross-Validation ---
    cv_scores = cross_val_score(
        model,
        X_scaled,
        y,
        cv=cv_strategy,
        scoring="accuracy"
    )

    results[name] = {
        "accuracy"  : acc,
        "precision" : precision,
        "recall"    : recall,
        "f1"        : f1,
        "cv_mean"   : cv_scores.mean(),
        "cv_std"    : cv_scores.std(),
        "cm"        : cm,
        "cv_scores" : cv_scores
    }

    # --- Print Summary ---
    print(f"\n{'─' * 45}")
    print(f"  {name}")
    print(f"{'─' * 45}")
    print(f"  Accuracy           : {acc:.4f}  ({acc * 100:.2f}%)")
    print(f"  Precision (wtd)    : {precision:.4f}")
    print(f"  Recall    (wtd)    : {recall:.4f}")
    print(f"  F1 Score  (wtd)    : {f1:.4f}")
    print(f"  CV Accuracy (10-fold): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    print(f"\n  Classification Report:")
    print(classification_report(
        y_test, y_pred,
        target_names=class_names,
        digits=4
    ))


# ============================================================
# Summary Table
# ============================================================

print("=" * 60)
print("  SUMMARY — All Models")
print("=" * 60)
print(f"{'Model':<22} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10} {'CV Mean':>10} {'CV Std':>8}")
print("─" * 82)
for name, r in results.items():
    print(
        f"{name:<22} "
        f"{r['accuracy']:>10.4f} "
        f"{r['precision']:>10.4f} "
        f"{r['recall']:>10.4f} "
        f"{r['f1']:>10.4f} "
        f"{r['cv_mean']:>10.4f} "
        f"{r['cv_std']:>8.4f}"
    )
best_model = max(results, key=lambda n: results[n]["f1"])
print(f"\n  ★  Best Model by F1 Score: {best_model} ({results[best_model]['f1']:.4f})")


# ============================================================
# Plot 1: Confusion Matrices (2 × 2 grid)
# ============================================================

cmaps = {
    "KNN"                : "Blues",
    "Decision Tree"      : "Greens",
    "Logistic Regression": "Oranges",
    "SVM"                : "Purples"
}

fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle("Confusion Matrices — All Models", fontsize=16, fontweight="bold", y=1.01)

for ax, (name, r) in zip(axes.flatten(), results.items()):
    disp = ConfusionMatrixDisplay(
        confusion_matrix=r["cm"],
        display_labels=class_names
    )
    disp.plot(ax=ax, cmap=cmaps[name], colorbar=False)
    ax.set_title(f"{name}  (Acc: {r['accuracy']:.4f})", fontsize=12, fontweight="bold")
    ax.tick_params(axis="x", rotation=15)

plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=150, bbox_inches="tight")
plt.show()


# ============================================================
# Plot 2: Metric Comparison Bar Chart
# ============================================================

model_names = list(results.keys())
metrics     = ["accuracy", "precision", "recall", "f1"]
metric_labels = ["Accuracy", "Precision", "Recall", "F1 Score"]
colors      = ["#4C72B0", "#55A868", "#C44E52", "#8172B2"]

x  = np.arange(len(model_names))
w  = 0.18
fig, ax = plt.subplots(figsize=(13, 6))

for i, (metric, label, color) in enumerate(zip(metrics, metric_labels, colors)):
    values = [results[m][metric] for m in model_names]
    bars = ax.bar(x + i * w, values, width=w, label=label, color=color, alpha=0.88)
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.003,
            f"{val:.3f}",
            ha="center", va="bottom", fontsize=8
        )

ax.set_xticks(x + w * 1.5)
ax.set_xticklabels(model_names, fontsize=11)
ax.set_ylim(0.88, 1.02)
ax.set_ylabel("Score", fontsize=12)
ax.set_title("Model Performance Comparison — Test Set Metrics", fontsize=14, fontweight="bold")
ax.legend(fontsize=10)
ax.grid(axis="y", linestyle="--", alpha=0.5)
ax.axhline(y=1.0, color="gray", linewidth=0.8, linestyle=":")

plt.tight_layout()
plt.savefig("metric_comparison.png", dpi=150, bbox_inches="tight")
plt.show()


# ============================================================
# Plot 3: Cross-Validation Score Distribution (Box Plot)
# ============================================================

fig, ax = plt.subplots(figsize=(10, 5))
cv_data = [results[m]["cv_scores"] for m in model_names]

bp = ax.boxplot(
    cv_data,
    labels=model_names,
    patch_artist=True,
    notch=False,
    medianprops=dict(color="black", linewidth=2)
)

box_colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B2"]
for patch, color in zip(bp["boxes"], box_colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)

for i, (m, color) in enumerate(zip(model_names, box_colors)):
    jitter = np.random.normal(i + 1, 0.04, size=len(results[m]["cv_scores"]))
    ax.scatter(jitter, results[m]["cv_scores"], alpha=0.6, s=25, color=color, zorder=3)

ax.set_ylabel("CV Accuracy (10-fold)", fontsize=12)
ax.set_title("Cross-Validation Score Distribution per Model", fontsize=14, fontweight="bold")
ax.set_ylim(0.85, 1.02)
ax.grid(axis="y", linestyle="--", alpha=0.5)
ax.axhline(y=1.0, color="gray", linewidth=0.8, linestyle=":")

plt.tight_layout()
plt.savefig("cv_boxplot.png", dpi=150, bbox_inches="tight")
plt.show()

print("\nDone. Plots saved: confusion_matrices.png | metric_comparison.png | cv_boxplot.png")
