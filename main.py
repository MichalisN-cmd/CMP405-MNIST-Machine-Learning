"""
CMP405 - Artificial Intelligence
MNIST Machine Learning Assignment

Parts implemented:
A1 - Supervised Learning using Logistic Regression
B  - Unsupervised Learning using K-Means
C1 - Semi-Supervised Learning using Label Propagation
C2 - K-Means + Cluster Labeling
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_openml
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from sklearn.semi_supervised import LabelPropagation
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    silhouette_score
)

warnings.filterwarnings("ignore")

# ---------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------

RANDOM_STATE = 42
RESULTS_DIR = "results"

os.makedirs(RESULTS_DIR, exist_ok=True)

print("=" * 60)
print("CMP405 - MNIST MACHINE LEARNING PROJECT")
print("=" * 60)


# ---------------------------------------------------------
# 1. LOAD MNIST
# ---------------------------------------------------------

print("\n[1/6] Loading MNIST dataset...")
print("This may take a few minutes the first time.")

mnist = fetch_openml(
    "mnist_784",
    version=1,
    as_frame=False,
    parser="auto"
)

X = mnist.data.astype("float32") / 255.0
y = mnist.target.astype(int)

print("Dataset loaded successfully.")
print("Images:", X.shape[0])
print("Features per image:", X.shape[1])
print("Classes:", np.unique(y))


# ---------------------------------------------------------
# SHOW SAMPLE MNIST IMAGES
# ---------------------------------------------------------

fig, axes = plt.subplots(2, 5, figsize=(10, 5))

for digit in range(10):
    index = np.where(y == digit)[0][0]

    axes.flat[digit].imshow(
        X[index].reshape(28, 28),
        cmap="gray"
    )

    axes.flat[digit].set_title(f"Digit {digit}")
    axes.flat[digit].axis("off")

plt.suptitle("MNIST Dataset Examples")
plt.tight_layout()

plt.savefig(
    os.path.join(RESULTS_DIR, "mnist_examples.png"),
    dpi=200
)

plt.close()

print("MNIST example image saved.")


# ---------------------------------------------------------
# TRAIN / TEST SPLIT
# ---------------------------------------------------------

# MNIST contains 70,000 images.
# We use 60,000 for training and 10,000 for testing.

X_train = X[:60000]
y_train = y[:60000]

X_test = X[60000:]
y_test = y[60000:]

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# ---------------------------------------------------------
# A1 - SUPERVISED LEARNING
# LOGISTIC REGRESSION
# ---------------------------------------------------------

print("\n" + "=" * 60)
print("A1 - SUPERVISED LEARNING")
print("Logistic Regression")
print("=" * 60)

print("\n[2/6] Training Logistic Regression...")

model = LogisticRegression(
    max_iter=100,
    solver="lbfgs"
)

model.fit(X_train, y_train)

print("Training completed.")

print("Making predictions...")

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

print("\nA1 RESULTS")
print("-" * 30)

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")


# Save A1 metrics

a1_results = pd.DataFrame({
    "Metric": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score"
    ],

    "Score": [
        accuracy,
        precision,
        recall,
        f1
    ]
})

a1_results.to_csv(
    os.path.join(
        RESULTS_DIR,
        "A1_supervised_metrics.csv"
    ),
    index=False
)


# Confusion Matrix

cm = confusion_matrix(y_test, y_pred)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=range(10)
)

display.plot(
    cmap="Blues",
    values_format="d"
)

plt.title(
    "A1 - Logistic Regression Confusion Matrix"
)

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "A1_confusion_matrix.png"
    ),
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print("A1 results saved.")


# ---------------------------------------------------------
# CREATE SMALLER STRATIFIED DATASET
# FOR B, C1 AND C2
# ---------------------------------------------------------

print("\n[3/6] Creating stratified working subset...")

# Using 10,000 samples keeps K-Means and
# Label Propagation computationally manageable.

X_subset, _, y_subset, _ = train_test_split(
    X_train,
    y_train,
    train_size=10000,
    stratify=y_train,
    random_state=RANDOM_STATE
)

print(
    "Working subset:",
    X_subset.shape
)


# ---------------------------------------------------------
# B - UNSUPERVISED LEARNING
# K-MEANS
# ---------------------------------------------------------

print("\n" + "=" * 60)
print("B - UNSUPERVISED LEARNING")
print("K-Means Clustering")
print("=" * 60)

print("\n[4/6] Running K-Means...")

kmeans = KMeans(
    n_clusters=10,
    random_state=RANDOM_STATE,
    n_init=10
)

clusters = kmeans.fit_predict(X_subset)

inertia = kmeans.inertia_

print("K-Means completed.")
print(f"Inertia / SSE: {inertia:.2f}")


# Silhouette can be expensive.
# We calculate it using a representative sample.

silhouette = silhouette_score(
    X_subset,
    clusters,
    sample_size=2000,
    random_state=RANDOM_STATE
)

print(
    f"Silhouette Coefficient: "
    f"{silhouette:.4f}"
)


# Cluster / real digit table

cluster_table = pd.crosstab(
    clusters,
    y_subset,
    rownames=["Cluster"],
    colnames=["Real Digit"]
)

cluster_table.to_csv(
    os.path.join(
        RESULTS_DIR,
        "B_cluster_distribution.csv"
    )
)


# Save metrics

b_results = pd.DataFrame({

    "Metric": [
        "Inertia / SSE",
        "Silhouette Coefficient"
    ],

    "Score": [
        inertia,
        silhouette
    ]
})

b_results.to_csv(
    os.path.join(
        RESULTS_DIR,
        "B_clustering_metrics.csv"
    ),
    index=False
)


# Show cluster centers

fig, axes = plt.subplots(
    2,
    5,
    figsize=(10, 5)
)

for i, center in enumerate(
    kmeans.cluster_centers_
):

    axes.flat[i].imshow(
        center.reshape(28, 28),
        cmap="gray"
    )

    axes.flat[i].set_title(
        f"Cluster {i}"
    )

    axes.flat[i].axis("off")

plt.suptitle(
    "K-Means Cluster Centers"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "B_cluster_centers.png"
    ),
    dpi=200
)

plt.close()

print("B results saved.")


# ---------------------------------------------------------
# C - CREATE 5% LABELED DATA
# STRATIFIED SAMPLING
# ---------------------------------------------------------

print("\n" + "=" * 60)
print("C - SEMI-SUPERVISED LEARNING")
print("=" * 60)

indices = np.arange(
    len(X_subset)
)

labeled_indices, unlabeled_indices = (
    train_test_split(

        indices,

        train_size=0.05,

        stratify=y_subset,

        random_state=RANDOM_STATE
    )
)

print(
    "Labeled samples (5%):",
    len(labeled_indices)
)

print(
    "Unlabeled samples (95%):",
    len(unlabeled_indices)
)


# ---------------------------------------------------------
# C1 - LABEL PROPAGATION
# ---------------------------------------------------------

print("\n[5/6] Running Label Propagation...")

# Label Propagation becomes memory-intensive
# with very large datasets.
#
# We use a stratified 3,000-sample subset.

X_lp, _, y_lp, _ = train_test_split(

    X_subset,
    y_subset,

    train_size=3000,

    stratify=y_subset,

    random_state=RANDOM_STATE
)

lp_indices = np.arange(
    len(X_lp)
)

lp_labeled, lp_unlabeled = (
    train_test_split(

        lp_indices,

        train_size=0.05,

        stratify=y_lp,

        random_state=RANDOM_STATE
    )
)

# -1 means the label is unknown.

semi_labels = np.full(
    len(y_lp),
    -1
)

semi_labels[lp_labeled] = (
    y_lp[lp_labeled]
)


label_prop = LabelPropagation(

    kernel="knn",

    n_neighbors=7,

    max_iter=1000
)

label_prop.fit(
    X_lp,
    semi_labels
)

lp_predictions = (
    label_prop.transduction_
)


# Evaluate ONLY the samples
# treated as unlabeled during training.

lp_accuracy = accuracy_score(

    y_lp[lp_unlabeled],

    lp_predictions[lp_unlabeled]
)

lp_precision = precision_score(

    y_lp[lp_unlabeled],

    lp_predictions[lp_unlabeled],

    average="weighted",

    zero_division=0
)

lp_recall = recall_score(

    y_lp[lp_unlabeled],

    lp_predictions[lp_unlabeled],

    average="weighted",

    zero_division=0
)

lp_f1 = f1_score(

    y_lp[lp_unlabeled],

    lp_predictions[lp_unlabeled],

    average="weighted",

    zero_division=0
)


print("\nC1 RESULTS")
print("-" * 30)

print(
    f"Accuracy:  {lp_accuracy:.4f}"
)

print(
    f"Precision: {lp_precision:.4f}"
)

print(
    f"Recall:    {lp_recall:.4f}"
)

print(
    f"F1-score:  {lp_f1:.4f}"
)


# Save metrics

c1_results = pd.DataFrame({

    "Metric": [

        "Accuracy",
        "Precision",
        "Recall",
        "F1-score"
    ],

    "Score": [

        lp_accuracy,
        lp_precision,
        lp_recall,
        lp_f1
    ]
})

c1_results.to_csv(

    os.path.join(

        RESULTS_DIR,

        "C1_label_propagation_metrics.csv"
    ),

    index=False
)


# Confusion matrix

cm_lp = confusion_matrix(

    y_lp[lp_unlabeled],

    lp_predictions[lp_unlabeled]
)

display = ConfusionMatrixDisplay(

    confusion_matrix=cm_lp,

    display_labels=range(10)
)

display.plot(

    cmap="Blues",

    values_format="d"
)

plt.title(

    "C1 - Label Propagation Confusion Matrix"
)

plt.savefig(

    os.path.join(

        RESULTS_DIR,

        "C1_confusion_matrix.png"
    ),

    dpi=200,

    bbox_inches="tight"
)

plt.close()

print("C1 results saved.")


# ---------------------------------------------------------
# C2 - K-MEANS + CLUSTER LABELING
# ---------------------------------------------------------

print("\n[6/6] Running Cluster Labeling...")

# Determine the label of each cluster
# using ONLY the available 5% labeled data.

cluster_labels = {}

for cluster_id in range(10):

    labeled_in_cluster = [

        index

        for index in labeled_indices

        if clusters[index]
        == cluster_id
    ]

    if len(labeled_in_cluster) > 0:

        labels = y_subset[
            labeled_in_cluster
        ]

        majority_label = np.bincount(
            labels
        ).argmax()

        cluster_labels[
            cluster_id
        ] = majority_label

    else:

        cluster_labels[
            cluster_id
        ] = -1


print(
    "Cluster -> Digit mapping:"
)

print(cluster_labels)


# Predict unlabeled samples

cluster_predictions = np.array([

    cluster_labels[
        clusters[index]
    ]

    for index in unlabeled_indices
])


c2_accuracy = accuracy_score(

    y_subset[
        unlabeled_indices
    ],

    cluster_predictions
)

c2_precision = precision_score(

    y_subset[
        unlabeled_indices
    ],

    cluster_predictions,

    average="weighted",

    zero_division=0
)

c2_recall = recall_score(

    y_subset[
        unlabeled_indices
    ],

    cluster_predictions,

    average="weighted",

    zero_division=0
)

c2_f1 = f1_score(

    y_subset[
        unlabeled_indices
    ],

    cluster_predictions,

    average="weighted",

    zero_division=0
)


print("\nC2 RESULTS")
print("-" * 30)

print(
    f"Accuracy:  {c2_accuracy:.4f}"
)

print(
    f"Precision: {c2_precision:.4f}"
)

print(
    f"Recall:    {c2_recall:.4f}"
)

print(
    f"F1-score:  {c2_f1:.4f}"
)


# Save metrics

c2_results = pd.DataFrame({

    "Metric": [

        "Accuracy",
        "Precision",
        "Recall",
        "F1-score"
    ],

    "Score": [

        c2_accuracy,
        c2_precision,
        c2_recall,
        c2_f1
    ]
})

c2_results.to_csv(

    os.path.join(

        RESULTS_DIR,

        "C2_cluster_labeling_metrics.csv"
    ),

    index=False
)


# Confusion Matrix

cm_c2 = confusion_matrix(

    y_subset[
        unlabeled_indices
    ],

    cluster_predictions
)

display = ConfusionMatrixDisplay(

    confusion_matrix=cm_c2,

    display_labels=range(10)
)

display.plot(

    cmap="Blues",

    values_format="d"
)

plt.title(

    "C2 - Cluster Labeling Confusion Matrix"
)

plt.savefig(

    os.path.join(

        RESULTS_DIR,

        "C2_confusion_matrix.png"
    ),

    dpi=200,

    bbox_inches="tight"
)

plt.close()


# ---------------------------------------------------------
# FINAL COMPARISON
# ---------------------------------------------------------

comparison = pd.DataFrame({

    "Method": [

        "Supervised - Logistic Regression",

        "Semi-Supervised - Label Propagation",

        "Semi-Supervised - Cluster Labeling"
    ],

    "Accuracy": [

        accuracy,

        lp_accuracy,

        c2_accuracy
    ],

    "Precision": [

        precision,

        lp_precision,

        c2_precision
    ],

    "Recall": [

        recall,

        lp_recall,

        c2_recall
    ],

    "F1-score": [

        f1,

        lp_f1,

        c2_f1
    ]
})


comparison.to_csv(

    os.path.join(

        RESULTS_DIR,

        "final_comparison.csv"
    ),

    index=False
)


print("\n" + "=" * 60)

print(
    "FINAL COMPARISON"
)

print("=" * 60)

print(
    comparison.to_string(
        index=False
    )
)


# Comparison graph

comparison.set_index(
    "Method"
)[
    [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score"
    ]
].plot(

    kind="bar",

    figsize=(11, 6)
)

plt.title(
    "Comparison of Machine Learning Methods"
)

plt.ylabel(
    "Score"
)

plt.ylim(
    0,
    1
)

plt.xticks(
    rotation=15,
    ha="right"
)

plt.tight_layout()

plt.savefig(

    os.path.join(

        RESULTS_DIR,

        "final_comparison.png"
    ),

    dpi=200
)

plt.close()


print("\n" + "=" * 60)

print(
    "PROJECT COMPLETED SUCCESSFULLY"
)

print("=" * 60)

print(
    "\nAll results were saved in:"
)

print(
    RESULTS_DIR + "/"
)

print(
    "\nNext step: Part A2 - "
    "20 handwritten digit images."
)