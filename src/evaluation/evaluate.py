
from pathlib import Path
import csv
import json

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score

from src.models.patchcore import CATEGORY, PROJECT_ROOT, IMAGE_SIZE
from src.models.anomaly_detector import load_memory_bank, detect_anomaly


# --------------------------------------------------
# 1. Dataset paths
# --------------------------------------------------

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

RESULTS_DIR = PROJECT_ROOT / "experiments"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Find test images and their ground-truth masks
# --------------------------------------------------

def get_test_images():

    image_extensions = ("*.png", "*.jpg", "*.jpeg")
    test_samples = []

    for defect_folder in sorted(TEST_DIR.iterdir()):

        if not defect_folder.is_dir():
            continue

        defect_type = defect_folder.name

        for extension in image_extensions:
            for image_path in sorted(defect_folder.glob(extension)):

                if defect_type == "good":
                    label = 0
                    mask_path = None

                else:
                    label = 1

                    mask_path = (
                        GROUND_TRUTH_DIR
                        / defect_type
                        / f"{image_path.stem}_mask.png"
                    )

                    if not mask_path.exists():
                        raise FileNotFoundError(
                            f"Ground-truth mask missing: {mask_path}"
                        )

                test_samples.append(
                    (image_path, label, defect_type, mask_path)
                )

    if not test_samples:
        raise RuntimeError("No test images found.")

    return test_samples


# --------------------------------------------------
# 3. Load ground-truth mask
# --------------------------------------------------

def load_ground_truth_mask(mask_path):

    if mask_path is None:
        return np.zeros(
            (IMAGE_SIZE, IMAGE_SIZE),
            dtype=np.uint8
        )

    mask = Image.open(mask_path).convert("L")

    mask = mask.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.NEAREST
    )

    mask = np.array(mask)

    return (mask > 0).astype(np.uint8)


# --------------------------------------------------
# 4. Evaluate PatchCore
# --------------------------------------------------

def evaluate():

    print("\nLoading PatchCore memory bank...")

    memory_bank = load_memory_bank()

    test_samples = get_test_images()

    image_labels = []
    image_scores = []

    all_pixel_labels = []
    all_pixel_scores = []

    # Thresholds for localization evaluation
    thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]

    # Store pixel-level TP, FP and FN for each threshold
    threshold_counts = {
        threshold: {
            "tp": 0,
            "fp": 0,
            "fn": 0
        }
        for threshold in thresholds
    }

    csv_rows = []

    print(f"\nCategory: {CATEGORY}")
    print(f"Total test images: {len(test_samples)}")
    print("\nStarting evaluation...\n")

    for index, (image_path, label, defect_type, mask_path) in enumerate(
        test_samples, start=1
    ):

        # Generate anomaly map and image-level score
        anomaly_map, image_score = detect_anomaly(
            image_path,
            memory_bank
        )

        anomaly_map = (
            anomaly_map.detach()
            .cpu()
            .numpy()
            .squeeze()
        )

        # Save raw anomaly map
        anomaly_map_path = (
            PROCESSED_DIR
            / f"{CATEGORY}_{defect_type}_{image_path.stem}_anomaly_map.npy"
        )

        np.save(
            anomaly_map_path,
            anomaly_map.astype(np.float32)
        )

        # Load ground-truth mask
        ground_truth = load_ground_truth_mask(mask_path)

        # Normalize anomaly map separately for this image
        minimum = np.min(anomaly_map)
        maximum = np.max(anomaly_map)

        if maximum - minimum < 1e-8:
            normalized_map = np.zeros_like(
                anomaly_map,
                dtype=np.float32
            )
        else:
            normalized_map = (
                (anomaly_map - minimum) / (maximum - minimum)
            )

        # Calculate localization metrics at every threshold
        gt_mask = ground_truth.astype(bool)

        for threshold in thresholds:

            pred_mask = normalized_map >= threshold

            threshold_counts[threshold]["tp"] += np.logical_and(
                pred_mask,
                gt_mask
            ).sum()

            threshold_counts[threshold]["fp"] += np.logical_and(
                pred_mask,
                ~gt_mask
            ).sum()

            threshold_counts[threshold]["fn"] += np.logical_and(
                ~pred_mask,
                gt_mask
            ).sum()

        # Store image-level results
        image_score = float(image_score)

        image_labels.append(label)
        image_scores.append(image_score)

        # Store pixel-level results for AUROC
        all_pixel_labels.append(ground_truth.flatten())
        all_pixel_scores.append(anomaly_map.flatten())

        # Store CSV information
        csv_rows.append({
            "image": image_path.name,
            "defect_type": defect_type,
            "label": label,
            "anomaly_score": image_score
        })

        print(
            f"[{index}/{len(test_samples)}] "
            f"{image_path.name} | "
            f"Label: {label} | "
            f"Score: {image_score:.4f}"
        )

    # --------------------------------------------------
    # 5. Calculate AUROC metrics
    # --------------------------------------------------

    image_labels = np.array(image_labels)
    image_scores = np.array(image_scores)

    pixel_labels = np.concatenate(all_pixel_labels)
    pixel_scores = np.concatenate(all_pixel_scores)

    if len(np.unique(image_labels)) < 2:
        raise ValueError(
            "Image AUROC requires both normal and defective images."
        )

    if len(np.unique(pixel_labels)) < 2:
        raise ValueError(
            "Pixel AUROC requires both normal and anomalous pixels."
        )

    image_auroc = roc_auc_score(
        image_labels,
        image_scores
    )

    pixel_auroc = roc_auc_score(
        pixel_labels,
        pixel_scores
    )

    # --------------------------------------------------
    # 6. Calculate metrics for each threshold
    # --------------------------------------------------

    print("\nTHRESHOLD ANALYSIS")
    print("-" * 55)

    threshold_results = {}

    for threshold in thresholds:

        tp = threshold_counts[threshold]["tp"]
        fp = threshold_counts[threshold]["fp"]
        fn = threshold_counts[threshold]["fn"]

        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)

        f1_score = (
            2 * precision * recall
            / (precision + recall + 1e-8)
        )

        threshold_results[threshold] = {
            "precision": precision,
            "recall": recall,
            "f1_score": f1_score
        }

        print(
            f"Threshold: {threshold:.1f} | "
            f"Precision: {precision:.4f} | "
            f"Recall: {recall:.4f} | "
            f"F1: {f1_score:.4f}"
        )

    # --------------------------------------------------
    # 7. Select best threshold
    # --------------------------------------------------

    best_threshold = max(
        threshold_results,
        key=lambda t: threshold_results[t]["f1_score"]
    )

    best_metrics = threshold_results[best_threshold]
        # --------------------------------------------------
    # Save complete evaluation metrics as JSON
    # --------------------------------------------------

    normal_count = int((image_labels == 0).sum())
    defective_count = int((image_labels == 1).sum())

    metrics_data = {
        "category": CATEGORY,
        "total_images": int(len(image_labels)),
        "normal_images": normal_count,
        "defective_images": defective_count,

        "image_auroc": float(image_auroc),
        "pixel_auroc": float(pixel_auroc),

        "localization_metrics": {
            "normalization": "Per-image min-max normalization",
            "threshold_results": {
                str(threshold): {
                    "precision": float(values["precision"]),
                    "recall": float(values["recall"]),
                    "f1_score": float(values["f1_score"])
                }
                for threshold, values in threshold_results.items()
            },
            "best_threshold": float(best_threshold),
            "best_metrics": {
                "precision": float(best_metrics["precision"]),
                "recall": float(best_metrics["recall"]),
                "f1_score": float(best_metrics["f1_score"])
            }
        }
    }

    metrics_path = RESULTS_DIR / f"{CATEGORY}_metrics.json"

    with open(metrics_path, "w") as file:
        json.dump(metrics_data, file, indent=4)

    print(f"\nEvaluation metrics saved to: {metrics_path}")

    # --------------------------------------------------
    # 8. Save CSV results
    # --------------------------------------------------

    csv_path = RESULTS_DIR / f"{CATEGORY}_predictions.csv"

    with open(csv_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "image",
                "defect_type",
                "label",
                "anomaly_score"
            ]
        )

        writer.writeheader()
        writer.writerows(csv_rows)

    # --------------------------------------------------
    # 9. Display final evaluation results
    # --------------------------------------------------

    print("\n" + "=" * 55)
    print("PATCHCORE EVALUATION RESULTS")
    print("=" * 55)

    print(f"Category        : {CATEGORY}")
    print(f"Image AUROC     : {image_auroc:.4f}")
    print(f"Pixel AUROC     : {pixel_auroc:.4f}")

    print("\nBEST LOCALIZATION METRICS")
    print("-" * 55)

    print(f"Best Threshold  : {best_threshold:.1f}")
    print(f"Precision       : {best_metrics['precision']:.4f}")
    print(f"Recall          : {best_metrics['recall']:.4f}")
    print(f"F1 Score        : {best_metrics['f1_score']:.4f}")

    print(f"\nPredictions saved to: {csv_path}")

    print("\nEvaluation completed successfully!")


if __name__ == "__main__":
    evaluate()
