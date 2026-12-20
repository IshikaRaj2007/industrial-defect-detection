
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from PIL import Image

from src.models.patchcore import CATEGORY, PROJECT_ROOT


# ============================================================
# 1. DATASET PATHS
# ============================================================

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

TEST_DIR = (
    PROJECT_ROOT
    / "data"
    / "MVTecAD"
    / CATEGORY
    / "test"
)

GROUND_TRUTH_DIR = (
    PROJECT_ROOT
    / "data"
    / "MVTecAD"
    / CATEGORY
    / "ground_truth"
)

IMAGE_SIZE = (256, 256)
THRESHOLD = 0.5


# ============================================================
# 2. FIND A TEST IMAGE, ITS MASK AND ITS ANOMALY MAP
# ============================================================

def find_test_image():

    defect_folders = sorted(
        folder
        for folder in TEST_DIR.iterdir()
        if folder.is_dir() and folder.name != "good"
    )

    if not defect_folders:
        raise FileNotFoundError(
            f"No defective test folders found in: {TEST_DIR}"
        )

    for folder in defect_folders:

        images = sorted(
            list(folder.glob("*.png"))
            + list(folder.glob("*.jpg"))
            + list(folder.glob("*.jpeg"))
        )

        for image_path in images:

            mask_path = (
                GROUND_TRUTH_DIR
                / folder.name
                / f"{image_path.stem}_mask.png"
            )

            # Expected anomaly map filename
            anomaly_map_path = (
                PROCESSED_DIR
                / f"{CATEGORY}_{folder.name}_{image_path.stem}_anomaly_map.npy"
            )


            if mask_path.exists() and anomaly_map_path.exists():
                return image_path, mask_path, anomaly_map_path

    raise FileNotFoundError(
        "\nCould not find a matching test image, ground-truth mask "
        "and anomaly map.\n"
        f"Test directory: {TEST_DIR}\n"
        f"Ground-truth directory: {GROUND_TRUTH_DIR}\n"
        f"Processed directory: {PROCESSED_DIR}\n"
        "Check that evaluate.py has generated the anomaly maps."
    )


# ============================================================
# 3. LOAD IMAGE, ANOMALY MAP AND GROUND TRUTH
# ============================================================

def load_results():

    image_path, mask_path, anomaly_map_path = find_test_image()

    # Load original image
    original = Image.open(image_path).convert("RGB")
    original = original.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)

    original = np.asarray(original)

    # Load anomaly map
    anomaly_map = np.load(anomaly_map_path)
    anomaly_map = np.squeeze(anomaly_map)

    if anomaly_map.ndim != 2:
        raise ValueError(
            f"Expected a 2D anomaly map, got shape {anomaly_map.shape}"
        )

    anomaly_map = np.nan_to_num(
        anomaly_map,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    # Resize anomaly map
    anomaly_map_image = Image.fromarray(
        anomaly_map.astype(np.float32)
    )

    anomaly_map_image = anomaly_map_image.resize(
        IMAGE_SIZE,
        Image.Resampling.BILINEAR
    )

    anomaly_map = np.asarray(anomaly_map_image)

    # Load ground-truth mask
    ground_truth = Image.open(mask_path).convert("L")

    ground_truth = ground_truth.resize(
        IMAGE_SIZE,
        Image.Resampling.NEAREST
    )

    ground_truth = np.asarray(ground_truth)

    # Convert mask to binary values: 0 = normal, 1 = defect
    ground_truth = (ground_truth > 0).astype(bool)

    return original, anomaly_map, ground_truth, image_path


# ============================================================
# 4. NORMALIZE ANOMALY MAP
# ============================================================

def normalize_heatmap(anomaly_map):

    minimum = np.min(anomaly_map)
    maximum = np.max(anomaly_map)

    if maximum - minimum < 1e-8:
        return np.zeros_like(anomaly_map, dtype=np.float32)

    heatmap = (anomaly_map - minimum) / (maximum - minimum)

    return heatmap.astype(np.float32)


# ============================================================
# 5. CREATE CONFUSION MAP AND CALCULATE METRICS
# ============================================================

def calculate_localization_metrics(heatmap, ground_truth):

    # Convert anomaly heatmap into predicted binary mask
    pred_mask = heatmap >= THRESHOLD

    gt_mask = ground_truth.astype(bool)

    # Ensure dimensions match
    if pred_mask.shape != gt_mask.shape:
        raise ValueError(
            f"Mask dimensions do not match: "
            f"prediction={pred_mask.shape}, ground truth={gt_mask.shape}"
        )

    # Calculate confusion regions
    TP = np.logical_and(pred_mask, gt_mask)
    FP = np.logical_and(pred_mask, ~gt_mask)
    FN = np.logical_and(~pred_mask, gt_mask)
    TN = np.logical_and(~pred_mask, ~gt_mask)

    # Create RGB confusion map
    confusion_map = np.zeros(
        (*gt_mask.shape, 3),
        dtype=np.uint8
    )

    confusion_map[TN] = [0, 0, 0]        # True Negative: Black
    confusion_map[FP] = [255, 0, 0]      # False Positive: Red
    confusion_map[FN] = [0, 0, 255]      # False Negative: Blue
    confusion_map[TP] = [0, 255, 0]      # True Positive: Green

    # Calculate metrics
    tp = np.sum(TP)
    fp = np.sum(FP)
    fn = np.sum(FN)
    tn = np.sum(TN)

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)

    f1 = (
        2 * precision * recall
        / (precision + recall + 1e-8)
    )

    return confusion_map, precision, recall, f1, tp, fp, fn, tn


# ============================================================
# 6. DISPLAY ALL VISUALIZATIONS
# ============================================================

def visualize():

    print("\nLoading test image and anomaly map...")

    original, anomaly_map, ground_truth, image_path = load_results()

    # Normalize heatmap
    heatmap = normalize_heatmap(anomaly_map)

    # Calculate localization metrics
    (
        confusion_map,
        precision,
        recall,
        f1,
        tp,
        fp,
        fn,
        tn
    ) = calculate_localization_metrics(heatmap, ground_truth)

    # Create figure with five panels
    fig, axes = plt.subplots(
        1,
        5,
        figsize=(22, 5)
    )

    # Panel 1: Original image
    axes[0].imshow(original)
    axes[0].set_title("Original Image")

    # Panel 2: Anomaly heatmap
    axes[1].imshow(
        heatmap,
        cmap="jet",
        vmin=0,
        vmax=1
    )
    axes[1].set_title("Anomaly Heatmap")

    # Panel 3: Overlay
    axes[2].imshow(original)

    axes[2].imshow(
        heatmap,
        cmap="jet",
        alpha=0.45,
        vmin=0,
        vmax=1
    )

    axes[2].set_title("Anomaly Overlay")

    # Panel 4: Ground truth
    axes[3].imshow(
        ground_truth,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[3].set_title("Ground Truth Mask")

    # Panel 5: Prediction vs Ground Truth
    axes[4].imshow(confusion_map)

    axes[4].set_title(
        f"Localization Analysis\nF1: {f1:.3f}"
    )

    # Hide axis ticks
    for ax in axes:
        ax.axis("off")

    # Main title
    fig.suptitle(
        f"PatchCore Defect Detection - {CATEGORY}\n"
        f"Test Image: {image_path.name}",
        fontsize=15
    )

    plt.tight_layout()

    # Save visualization
    output_path = (
        PROCESSED_DIR
        / f"{CATEGORY}_comparison.png"
    )

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    print("\nVisualization saved at:", output_path)
    print("Test image:", image_path.name)

    # Print metrics
    print("\n========== DEFECT LOCALIZATION METRICS ==========")
    print(f"Threshold : {THRESHOLD}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")

    print("\n========== CONFUSION REGIONS ==========")
    print(f"True Positives  : {tp}")
    print(f"False Positives : {fp}")
    print(f"False Negatives : {fn}")
    print(f"True Negatives  : {tn}")

    print("\nColor legend:")
    print("Green  = Correctly detected defect")
    print("Red    = Incorrectly predicted defect")
    print("Blue   = Missed defect")
    print("Black  = Correctly predicted normal region")

    plt.show()

    plt.close(fig)


# ============================================================
# 7. RUN PROGRAM
# ============================================================

if __name__ == "__main__":
    visualize()
