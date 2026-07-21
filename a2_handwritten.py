"""
CMP405 - Part A2
Evaluation on New Handwritten Digits

Tests 20 handwritten digits that do not belong to MNIST.
The handwritten images are used ONLY for evaluation.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image, ImageOps, ImageEnhance

from sklearn.datasets import fetch_openml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ---------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------

IMAGE_PATH = "handwritten_digits.png"
RESULTS_DIR = "results"
DIGITS_DIR = "handwritten_digits"

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(DIGITS_DIR, exist_ok=True)

print("=" * 60)
print("CMP405 - PART A2")
print("EVALUATION ON NEW HANDWRITTEN DIGITS")
print("=" * 60)


# ---------------------------------------------------------
# 1. LOAD ORIGINAL PHOTO
# ---------------------------------------------------------

print("\n[1/5] Loading handwritten digit photo...")

image = Image.open(IMAGE_PATH).convert("L")

print("Image size:", image.size)


# ---------------------------------------------------------
# 2. CROP THE 20 DIGITS
# ---------------------------------------------------------

print("\n[2/5] Extracting 20 handwritten digits...")

width, height = image.size

# Crop to the area of the page containing the digits.
# Values are percentages so the code is reasonably
# independent of exact image resolution.

page_crop = image.crop((
    int(width * 0.10),
    int(height * 0.04),
    int(width * 0.82),
    int(height * 0.72)
))

crop_width, crop_height = page_crop.size

# The handwritten digits are arranged in:
#
# Row 1: 0 1 2 3 4
# Row 2: 5 6 7 8 9
# Row 3: 0 1 2 3 4
# Row 4: 5 6 7 8 9

true_labels = [
    0, 1, 2, 3, 4,
    5, 6, 7, 8, 9,
    0, 1, 2, 3, 4,
    5, 6, 7, 8, 9
]

# Approximate centers based on the regular 5-column,
# 4-row layout.

x_centers = [
    0.12,
    0.31,
    0.50,
    0.69,
    0.88
]

y_centers = [
     0.10,   # first row: 0 1 2 3 4
    0.29,   # second row: 5 6 7 8 9
    0.59,   # third row: 0 1 2 3 4
    0.75
]

processed_digits = []

digit_number = 0

for row, y_center in enumerate(y_centers):

    for col, x_center in enumerate(x_centers):

        center_x = int(crop_width * x_center)
        center_y = int(crop_height * y_center)

        box_width = int(crop_width * 0.11)
        box_height = int(crop_height * 0.075)

        left = max(0, center_x - box_width // 2)
        top = max(0, center_y - box_height // 2)

        right = min(
            crop_width,
            center_x + box_width // 2
        )

        bottom = min(
            crop_height,
            center_y + box_height // 2
        )

        digit_crop = page_crop.crop((
            left,
            top,
            right,
            bottom
        ))

        # Improve contrast.
        digit_crop = ImageOps.autocontrast(
            digit_crop
        )

        digit_crop = ImageEnhance.Contrast(
            digit_crop
        ).enhance(2.0)

        # MNIST uses white digits on black background.
        digit_crop = ImageOps.invert(
            digit_crop
        )

        # Resize while keeping aspect ratio.
        digit_crop.thumbnail(
            (20, 20),
            Image.Resampling.LANCZOS
        )

        # Place digit in center of a 28x28 black image.
        mnist_image = Image.new(
            "L",
            (28, 28),
            0
        )

        paste_x = (
            28 - digit_crop.width
        ) // 2

        paste_y = (
            28 - digit_crop.height
        ) // 2

        mnist_image.paste(
            digit_crop,
            (paste_x, paste_y)
        )

        # Save processed digit.
        label = true_labels[digit_number]

        filename = (
            f"digit_{digit_number + 1:02d}"
            f"_label_{label}.png"
        )

        mnist_image.save(
            os.path.join(
                DIGITS_DIR,
                filename
            )
        )

        # Convert to normalized numpy array.
        digit_array = np.array(
            mnist_image
        ).astype("float32") / 255.0

        processed_digits.append(
            digit_array.flatten()
        )

        digit_number += 1

        # ---------------------------------------------------------
# MANUAL DIGIT POSITIONS
# ---------------------------------------------------------
#
# Exact approximate centers of the 20 digits in the
# ORIGINAL photograph.
#
# Order:
# 0 1 2 3 4
# 5 6 7 8 9
# 0 1 2 3 4
# 5 6 7 8 9

# Positions are percentages of the original image size,
# so they work regardless of image resolution.

digit_centers_normalized = [
    # Row 1: 0 1 2 3 4
    (0.22, 0.11),
    (0.34, 0.11),
    (0.46, 0.11),
    (0.59, 0.11),
    (0.73, 0.10),

    # Row 2: 5 6 7 8 9
    (0.21, 0.22),
    (0.34, 0.21),
    (0.46, 0.21),
    (0.58, 0.21),
    (0.71, 0.21),

    # Row 3: 0 1 2 3 4
    (0.20, 0.43),
    (0.34, 0.43),
    (0.44, 0.42),
    (0.54, 0.42),
    (0.67, 0.42),

    # Row 4: 5 6 7 8 9
    (0.19, 0.555),
    (0.32, 0.555),
    (0.43, 0.555),
    (0.54, 0.555),
    (0.65, 0.555)
]

digit_centers = [
    (
        int(width * x),
        int(height * y)
    )
    for x, y in digit_centers_normalized
]

processed_digits = []

# Size of crop around each handwritten digit.
BOX_WIDTH = 100
BOX_HEIGHT = 120

for digit_number, (center_x, center_y) in enumerate(
    digit_centers
):

    left = max(
        0,
        center_x - BOX_WIDTH // 2
    )

    top = max(
        0,
        center_y - BOX_HEIGHT // 2
    )

    right = min(
        width,
        center_x + BOX_WIDTH // 2
    )

    bottom = min(
        height,
        center_y + BOX_HEIGHT // 2
    )

    # IMPORTANT:
    # Crop directly from original image,
    # not from page_crop.

    digit_crop = image.crop(
        (
            left,
            top,
            right,
            bottom
        )
    )

    # -----------------------------------------------------
    # CLEAN IMAGE
    # -----------------------------------------------------

    # Increase contrast.
    digit_crop = ImageOps.autocontrast(
        digit_crop
    )

    # Convert to numpy for thresholding.
    digit_array = np.array(
        digit_crop
    )

    # White paper should become black.
    # Dark handwriting should become white.
    #
    # Pixels darker than 180 are considered handwriting.

    binary = np.where(
        digit_array < 180,
        255,
        0
    ).astype(
        np.uint8
    )

    digit_binary = Image.fromarray(
        binary
    )

    # -----------------------------------------------------
    # FIND ACTUAL DIGIT BOUNDING BOX
    # -----------------------------------------------------

    bbox = digit_binary.getbbox()

    if bbox is not None:

        digit_binary = digit_binary.crop(
            bbox
        )

    # -----------------------------------------------------
    # RESIZE LIKE MNIST
    # -----------------------------------------------------

    # Keep digit inside approximately 20x20 pixels.
    digit_binary.thumbnail(
        (20, 20),
        Image.Resampling.LANCZOS
    )

    # Create standard MNIST 28x28 image.
    mnist_image = Image.new(
        "L",
        (28, 28),
        0
    )

    # Center the digit.
    paste_x = (
        28 - digit_binary.width
    ) // 2

    paste_y = (
        28 - digit_binary.height
    ) // 2

    mnist_image.paste(
        digit_binary,
        (
            paste_x,
            paste_y
        )
    )

    # -----------------------------------------------------
    # SAVE INDIVIDUAL DIGIT
    # -----------------------------------------------------

    label = true_labels[
        digit_number
    ]

    filename = (
        f"digit_"
        f"{digit_number + 1:02d}"
        f"_label_{label}.png"
    )

    mnist_image.save(
        os.path.join(
            DIGITS_DIR,
            filename
        )
    )

    # Normalize 0-1 like MNIST.
    final_array = np.array(
        mnist_image
    ).astype(
        "float32"
    ) / 255.0

    processed_digits.append(
        final_array.flatten()
    )


X_handwritten = np.array(
    processed_digits
)

y_handwritten = np.array(
    true_labels
)

print(
    f"Successfully extracted "
    f"{len(X_handwritten)} digits."
)


# ---------------------------------------------------------
# 3. DISPLAY THE PROCESSED DIGITS
# ---------------------------------------------------------

fig, axes = plt.subplots(
    4,
    5,
    figsize=(10, 8)
)

for i in range(20):

    axes.flat[i].imshow(
        X_handwritten[i].reshape(28, 28),
        cmap="gray"
    )

    axes.flat[i].set_title(
        f"True: {y_handwritten[i]}"
    )

    axes.flat[i].axis("off")

plt.suptitle(
    "20 Handwritten Digits After MNIST Preprocessing"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "A2_processed_handwritten_digits.png"
    ),
    dpi=200
)

plt.close()

print(
    "Processed digit preview saved."
)


# ---------------------------------------------------------
# 4. LOAD MNIST AND RECREATE THE A1 MODEL
# ---------------------------------------------------------

print("\n[3/5] Loading MNIST...")

mnist = fetch_openml(
    "mnist_784",
    version=1,
    as_frame=False,
    parser="auto"
)

X = mnist.data.astype(
    "float32"
) / 255.0

y = mnist.target.astype(int)

X_train = X[:60000]
y_train = y[:60000]

print(
    "MNIST loaded."
)

print(
    "\n[4/5] Loading the A1 model configuration..."
)

# IMPORTANT:
# This is the exact same model and training data
# configuration used in Part A1.
#
# The 20 handwritten digits are NOT used for training.

model = LogisticRegression(
    max_iter=100,
    solver="lbfgs"
)

model.fit(
    X_train,
    y_train
)

print(
    "A1 model ready."
)


# ---------------------------------------------------------
# 5. TEST HANDWRITTEN DIGITS
# ---------------------------------------------------------

print(
    "\n[5/5] Predicting handwritten digits..."
)

predictions = model.predict(
    X_handwritten
)


# Print each result.

print("\n" + "=" * 60)
print("INDIVIDUAL PREDICTIONS")
print("=" * 60)

for i in range(20):

    status = (
        "CORRECT"
        if predictions[i]
        == y_handwritten[i]
        else "WRONG"
    )

    print(
        f"Image {i + 1:02d}: "
        f"True = {y_handwritten[i]} | "
        f"Predicted = {predictions[i]} | "
        f"{status}"
    )


# ---------------------------------------------------------
# METRICS
# ---------------------------------------------------------

accuracy = accuracy_score(
    y_handwritten,
    predictions
)

precision = precision_score(
    y_handwritten,
    predictions,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_handwritten,
    predictions,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    y_handwritten,
    predictions,
    average="weighted",
    zero_division=0
)


print("\n" + "=" * 60)
print("A2 RESULTS")
print("=" * 60)

print(
    f"Accuracy:  {accuracy:.4f} "
    f"({accuracy * 100:.2f}%)"
)

print(
    f"Precision: {precision:.4f}"
)

print(
    f"Recall:    {recall:.4f}"
)

print(
    f"F1-score:  {f1:.4f}"
)


# ---------------------------------------------------------
# SAVE RESULTS CSV
# ---------------------------------------------------------

prediction_results = pd.DataFrame({

    "Image": [
        f"Digit {i + 1}"
        for i in range(20)
    ],

    "True Label":
        y_handwritten,

    "Predicted Label":
        predictions,

    "Correct":
        predictions == y_handwritten
})

prediction_results.to_csv(
    os.path.join(
        RESULTS_DIR,
        "A2_predictions.csv"
    ),
    index=False
)


metrics = pd.DataFrame({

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

metrics.to_csv(
    os.path.join(
        RESULTS_DIR,
        "A2_handwritten_metrics.csv"
    ),
    index=False
)


# ---------------------------------------------------------
# CONFUSION MATRIX
# ---------------------------------------------------------

cm = confusion_matrix(
    y_handwritten,
    predictions,
    labels=range(10)
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=range(10)
)

display.plot(
    cmap="Blues",
    values_format="d"
)

plt.title(
    "A2 - Handwritten Digits Confusion Matrix"
)

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "A2_confusion_matrix.png"
    ),
    dpi=200,
    bbox_inches="tight"
)

plt.close()


# ---------------------------------------------------------
# PREDICTION VISUALIZATION
# ---------------------------------------------------------

fig, axes = plt.subplots(
    4,
    5,
    figsize=(10, 8)
)

for i in range(20):

    axes.flat[i].imshow(
        X_handwritten[i].reshape(28, 28),
        cmap="gray"
    )

    axes.flat[i].set_title(
        f"True: {y_handwritten[i]}\n"
        f"Pred: {predictions[i]}"
    )

    axes.flat[i].axis("off")

plt.suptitle(
    "A2 - Actual vs Predicted Handwritten Digits"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "A2_predictions_visual.png"
    ),
    dpi=200
)

plt.close()


print("\nResults saved in results/")

print(
    "\nIMPORTANT: Open "
    "'results/A2_processed_handwritten_digits.png' "
    "and check that all 20 cropped digits look correct."
)

print("\nA2 COMPLETED.")