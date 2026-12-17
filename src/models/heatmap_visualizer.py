
from pathlib import Path

import torch
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from src.models.patchcore import CATEGORY, PROJECT_ROOT


# -----------------------------------------
# 1. Locate saved anomaly map
# -----------------------------------------

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

MAP_PATH = (
    PROCESSED_DIR
    / f"{CATEGORY}_anomaly_map.pt"
)

TEST_DIR = (
    PROJECT_ROOT
    / "data"
    / "MVTecAD"
    / CATEGORY
    / "test"
)


# -----------------------------------------
# 2. Load anomaly map and original image
# -----------------------------------------

def load_results():

    if not MAP_PATH.exists():
        raise FileNotFoundError(
            f"Anomaly map not found: {MAP_PATH}"
        )

    anomaly_map = torch.load(
        MAP_PATH,
        map_location="cpu",
        weights_only=True
    ).numpy()

    defect_folders = sorted(
        folder for folder in TEST_DIR.iterdir()
        if folder.is_dir() and folder.name != "good"
    )

    if not defect_folders:
        raise FileNotFoundError(
            "No defective test folder found."
        )

    image_paths = sorted(
        list(defect_folders[0].glob("*.png"))
        + list(defect_folders[0].glob("*.jpg"))
        + list(defect_folders[0].glob("*.jpeg"))
    )

    if not image_paths:
        raise FileNotFoundError(
            "No test image found."
        )

    original_image = Image.open(
        image_paths[0]
    ).convert("RGB").resize((256, 256))

    return original_image, anomaly_map, image_paths[0]


# -----------------------------------------
# 3. Normalize anomaly map
# -----------------------------------------

def normalize_heatmap(anomaly_map):

    anomaly_map = np.nan_to_num(
        anomaly_map,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    minimum = anomaly_map.min()
    maximum = anomaly_map.max()

    if maximum - minimum < 1e-8:
        return np.zeros_like(anomaly_map)

    return (
        (anomaly_map - minimum)
        / (maximum - minimum)
    )


# -----------------------------------------
# 4. Display visualization
# -----------------------------------------

def visualize():

    original, anomaly_map, image_path = load_results()

    heatmap = normalize_heatmap(anomaly_map)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Original image
    axes[0].imshow(original)
    axes[0].set_title("Original Image")

    # Anomaly heatmap
    axes[1].imshow(
        heatmap,
        cmap="jet",
        vmin=0,
        vmax=1
    )
    axes[1].set_title("Anomaly Heatmap")

    # Overlay
    axes[2].imshow(original)
    axes[2].imshow(
        heatmap,
        cmap="jet",
        alpha=0.45,
        vmin=0,
        vmax=1
    )
    axes[2].set_title("Anomaly Overlay")

    for ax in axes:
        ax.axis("off")

    plt.suptitle(
        f"PatchCore Defect Detection - {CATEGORY}"
    )

    plt.tight_layout()

    output_path = (
        PROCESSED_DIR
        / f"{CATEGORY}_heatmap.png"
    )

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.show()

    print("Visualization saved at:", output_path)
    print("Test image:", image_path.name)


if __name__ == "__main__":
    visualize()
