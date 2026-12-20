
from pathlib import Path
import csv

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

    csv_rows = []

    print(f"\nCategory: {CATEGORY}")
    print(f"Total test images: {len(test_samples)}")
    print("\nStarting evaluation...\n")

    for index, (image_path, label, defect_type, mask_path) in enumerate(
        test_samples, start=1
    ):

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
        # Save the raw anomaly map for this test image
        anomaly_map_path = (
        PROCESSED_DIR /
        f"{CATEGORY}_{defect_type}_{image_path.stem}_anomaly_map.npy"
        )

        np.save(anomaly_map_path, anomaly_map.astype(np.float32))
        

        ground_truth = load_ground_truth_mask(mask_path)

        image_score = float(image_score)

        image_labels.append(label)
        image_scores.append(image_score)

        all_pixel_labels.append(ground_truth.flatten())
        all_pixel_scores.append(anomaly_map.flatten())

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
    # 6. Save results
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

    print("\n" + "=" * 45)
    print("PATCHCORE EVALUATION RESULTS")
    print("=" * 45)

    print(f"Category       : {CATEGORY}")
    print(f"Image AUROC    : {image_auroc:.4f}")
    print(f"Pixel AUROC    : {pixel_auroc:.4f}")

    print(f"\nPredictions saved to: {csv_path}")

    print("\nEvaluation completed successfully!")


if __name__ == "__main__":
    evaluate()
