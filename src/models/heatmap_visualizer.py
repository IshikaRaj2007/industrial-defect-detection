
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

from src.models.patchcore import CATEGORY, PROJECT_ROOT


# ============================================================
# 1. CONFIGURATION AND DATASET PATHS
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
IMAGE_EXTENSIONS = ("*.png", "*.jpg", "*.jpeg")
MAX_EXAMPLES = 3


# ============================================================
# 2. FIND ALL TEST IMAGES
# ============================================================

def get_test_samples():

    if not TEST_DIR.exists():
        raise FileNotFoundError(
            f"Test directory not found: {TEST_DIR}"
        )

    samples = []

    for defect_folder in sorted(TEST_DIR.iterdir()):

        if not defect_folder.is_dir():
            continue

        defect_type = defect_folder.name

        image_paths = []

        for extension in IMAGE_EXTENSIONS:
            image_paths.extend(defect_folder.glob(extension))

        for image_path in sorted(image_paths):

            if defect_type == "good":
                mask_path = None

            else:
                mask_path = (
                    GROUND_TRUTH_DIR
                    / defect_type
                    / f"{image_path.stem}_mask.png"
                )

                if not mask_path.exists():
                    raise FileNotFoundError(
                        f"Ground-truth mask missing: {mask_path}"
                    )

            anomaly_map_path = (
                PROCESSED_DIR
                / f"{CATEGORY}_{defect_type}_{image_path.stem}_anomaly_map.npy"
            )

            if not anomaly_map_path.exists():
                raise FileNotFoundError(
                    f"Anomaly map missing: {anomaly_map_path}\n"
                    "Run the evaluation script for this category first."
                )

            samples.append(
                (
                    image_path,
                    mask_path,
                    anomaly_map_path,
                    defect_type
                )
            )

    if not samples:
        raise RuntimeError(
            f"No test images found in: {TEST_DIR}"
        )

    return samples


# ============================================================
# 3. LOAD IMAGE, ANOMALY MAP AND GROUND TRUTH
# ============================================================

def load_sample(image_path, mask_path, anomaly_map_path):

    original = Image.open(image_path).convert("RGB")

    original = original.resize(
        IMAGE_SIZE,
        Image.Resampling.BILINEAR
    )

    original = np.asarray(original)

    anomaly_map = np.squeeze(np.load(anomaly_map_path))

    if anomaly_map.ndim != 2:
        raise ValueError(
            f"Expected a 2D anomaly map for {image_path.name}, "
            f"got {anomaly_map.shape}"
        )

    anomaly_map = np.nan_to_num(
        anomaly_map.astype(np.float32),
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    anomaly_map_image = Image.fromarray(anomaly_map)

    anomaly_map_image = anomaly_map_image.resize(
        IMAGE_SIZE,
        Image.Resampling.BILINEAR
    )

    anomaly_map = np.asarray(
        anomaly_map_image,
        dtype=np.float32
    )

    if mask_path is None:

        # Normal images have no defect pixels.
        ground_truth = np.zeros(
            (IMAGE_SIZE[1], IMAGE_SIZE[0]),
            dtype=bool
        )

    else:

        mask = Image.open(mask_path).convert("L")

        mask = mask.resize(
            IMAGE_SIZE,
            Image.Resampling.NEAREST
        )

        ground_truth = np.asarray(mask) > 0

    return original, anomaly_map, ground_truth


# ============================================================
# 4. NORMALIZE ANOMALY MAP
# ============================================================

def normalize_heatmap(anomaly_map):

    minimum = float(np.min(anomaly_map))
    maximum = float(np.max(anomaly_map))

    if maximum - minimum < 1e-8:

        return np.zeros_like(
            anomaly_map,
            dtype=np.float32
        )

    return (
        (anomaly_map - minimum) / (maximum - minimum)
    ).astype(np.float32)


# ============================================================
# 5. DATASET-WIDE LOCALIZATION METRICS
# ============================================================

def calculate_dataset_metrics(samples):

    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_tn = 0

    for index, (
        image_path,
        mask_path,
        anomaly_map_path,
        defect_type
    ) in enumerate(samples, start=1):

        _, anomaly_map, ground_truth = load_sample(
            image_path,
            mask_path,
            anomaly_map_path
        )

        heatmap = normalize_heatmap(anomaly_map)

        predicted_mask = heatmap >= THRESHOLD

        total_tp += int(
            np.logical_and(
                predicted_mask,
                ground_truth
            ).sum()
        )

        total_fp += int(
            np.logical_and(
                predicted_mask,
                ~ground_truth
            ).sum()
        )

        total_fn += int(
            np.logical_and(
                ~predicted_mask,
                ground_truth
            ).sum()
        )

        total_tn += int(
            np.logical_and(
                ~predicted_mask,
                ~ground_truth
            ).sum()
        )

        print(
            f"\rEvaluating {index}/{len(samples)}: "
            f"{defect_type}/{image_path.name}",
            end="",
            flush=True
        )

    print()

    precision = total_tp / (total_tp + total_fp + 1e-8)

    recall = total_tp / (total_tp + total_fn + 1e-8)

    f1_score = (
        2 * precision * recall
        / (precision + recall + 1e-8)
    )

    return {
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "tn": total_tn,
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score
    }


# ============================================================
# 6. SAVE COMPARISON VISUALIZATION
# ============================================================

def save_comparison_montage(samples):

    defective_samples = [
        sample
        for sample in samples
        if sample[3] != "good"
    ]

    if not defective_samples:
        raise RuntimeError(
            f"No defective test images found for {CATEGORY}."
        )

    examples = defective_samples[:MAX_EXAMPLES]

    fig, axes = plt.subplots(
        len(examples),
        5,
        figsize=(20, 4.5 * len(examples)),
        squeeze=False
    )

    for row, (
        image_path,
        mask_path,
        anomaly_map_path,
        defect_type
    ) in enumerate(examples):

        original, anomaly_map, ground_truth = load_sample(
            image_path,
            mask_path,
            anomaly_map_path
        )

        heatmap = normalize_heatmap(anomaly_map)

        predicted_mask = heatmap >= THRESHOLD

        tp = np.logical_and(
            predicted_mask,
            ground_truth
        )

        fp = np.logical_and(
            predicted_mask,
            ~ground_truth
        )

        fn = np.logical_and(
            ~predicted_mask,
            ground_truth
        )

        tn = np.logical_and(
            ~predicted_mask,
            ~ground_truth
        )

        confusion_map = np.zeros(
            (*ground_truth.shape, 3),
            dtype=np.uint8
        )

        confusion_map[tn] = [0, 0, 0]
        confusion_map[fp] = [255, 0, 0]
        confusion_map[fn] = [0, 0, 255]
        confusion_map[tp] = [0, 255, 0]

        axes[row, 0].imshow(original)
        axes[row, 0].set_title(
            f"Original: {image_path.name}"
        )

        axes[row, 1].imshow(
            heatmap,
            cmap="jet",
            vmin=0,
            vmax=1
        )
        axes[row, 1].set_title("Anomaly Heatmap")

        axes[row, 2].imshow(original)

        axes[row, 2].imshow(
            heatmap,
            cmap="jet",
            alpha=0.45,
            vmin=0,
            vmax=1
        )

        axes[row, 2].set_title("Anomaly Overlay")

        axes[row, 3].imshow(
            ground_truth,
            cmap="gray",
            vmin=0,
            vmax=1
        )

        axes[row, 3].set_title("Ground Truth Mask")

        axes[row, 4].imshow(confusion_map)
        axes[row, 4].set_title("Confusion Map")

        for axis in axes[row]:
            axis.axis("off")

    fig.suptitle(
        f"PatchCore Dataset Visualization - {CATEGORY}\n"
        f"Representative defective samples | "
        f"Threshold: {THRESHOLD}",
        fontsize=16
    )

    plt.tight_layout(
        rect=(0, 0, 1, 0.94)
    )

    output_path = (
        PROCESSED_DIR
        / f"{CATEGORY}_dataset_comparison.png"
    )

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(
        f"\nComparison montage saved to: {output_path}"
    )


# ============================================================
# 7. MAIN VISUALIZATION FUNCTION
# ============================================================

def visualize():

    print("\n" + "=" * 60)

    print(
        f"PATCHCORE DATASET-WIDE VISUALIZATION: {CATEGORY}"
    )

    print("=" * 60)

    print("\nFinding test images and saved anomaly maps...")

    samples = get_test_samples()

    normal_count = sum(
        sample[3] == "good"
        for sample in samples
    )

    defective_count = len(samples) - normal_count

    print(f"Total test images : {len(samples)}")
    print(f"Normal images     : {normal_count}")
    print(f"Defective images  : {defective_count}")

    print("\nCalculating dataset-wide localization metrics...")

    metrics = calculate_dataset_metrics(samples)

    print("\n" + "=" * 60)

    print("DATASET-WIDE LOCALIZATION RESULTS")

    print("=" * 60)

    print(f"Category  : {CATEGORY}")
    print(f"Threshold : {THRESHOLD:.2f}")

    print(
        f"Precision : {metrics['precision']:.4f}"
    )

    print(
        f"Recall    : {metrics['recall']:.4f}"
    )

    print(
        f"F1 Score  : {metrics['f1_score']:.4f}"
    )

    print("\n" + "=" * 60)

    print("AGGREGATED PIXEL COUNTS")

    print("=" * 60)

    print(f"True Positives  : {metrics['tp']}")
    print(f"False Positives : {metrics['fp']}")
    print(f"False Negatives : {metrics['fn']}")
    print(f"True Negatives  : {metrics['tn']}")

    print("\nColor legend:")
    print("Green  = Correctly detected defect")
    print("Red    = Incorrectly predicted defect")
    print("Blue   = Missed defect")
    print("Black  = Correctly predicted normal region")

    save_comparison_montage(samples)

    print("\nVisualization completed successfully!")


if __name__ == "__main__":
    visualize()
