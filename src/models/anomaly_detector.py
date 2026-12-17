
from pathlib import Path
import math

import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from src.models.patchcore import (
    DEVICE,
    CATEGORY,
    PROJECT_ROOT,
    OUTPUT_PATH,
    transform,
    extract_patch_features,
)


# -----------------------------------------
# 1. Load the memory bank
# -----------------------------------------

def load_memory_bank():

    if not OUTPUT_PATH.exists():
        raise FileNotFoundError(
            f"Memory bank not found: {OUTPUT_PATH}"
        )

    memory_bank = torch.load(
        OUTPUT_PATH,
        map_location=DEVICE
    )

    memory_bank = memory_bank.float()

    print("Memory bank loaded!")
    print("Shape:", memory_bank.shape)

    return memory_bank


# -----------------------------------------
# 2. Calculate nearest-neighbour distances
# -----------------------------------------

def calculate_anomaly_scores(
    patch_features,
    memory_bank
):

    patch_features = patch_features.float()
    memory_bank = memory_bank.float()

    scores = []

    # Process patches in chunks to control RAM usage
    for start in tqdm(
        range(0, len(patch_features), 64),
        desc="Comparing patches"
    ):

        query = patch_features[start:start + 64]

        distances = torch.cdist(
            query,
            memory_bank,
            p=2
        )

        nearest_distances = distances.min(dim=1).values

        scores.append(nearest_distances)

    return torch.cat(scores)


# -----------------------------------------
# 3. Detect anomalies in one image
# -----------------------------------------

def detect_anomaly(image_path, memory_bank):

    image = Image.open(image_path).convert("RGB")

    image_tensor = transform(image).unsqueeze(0)

    patch_features = extract_patch_features(image_tensor)

    patch_scores = calculate_anomaly_scores(
        patch_features,
        memory_bank
    )

    # Convert patch scores into a spatial map
    side = math.isqrt(len(patch_scores))

    if side * side != len(patch_scores):
        raise ValueError("Patch count is not a square.")

    anomaly_map = patch_scores.reshape(
        1, 1, side, side
    )

    # Upsample to the input image resolution
    anomaly_map = F.interpolate(
        anomaly_map,
        size=(256, 256),
        mode="bilinear",
        align_corners=False
    )

    image_score = patch_scores.max().item()

    print("\nANOMALY DETECTION RESULTS")
    print("-------------------------")
    print("Image:", image_path.name)
    print("Patch count:", len(patch_scores))
    print("Image anomaly score:", image_score)
    print("Average patch score:", patch_scores.mean().item())
    print("Anomaly map shape:", anomaly_map.shape)

    return anomaly_map.squeeze().cpu(), image_score


# -----------------------------------------
# 4. Select a defective test image
# -----------------------------------------

def main():

    test_path = (
        PROJECT_ROOT
        / "data"
        / "MVTecAD"
        / CATEGORY
        / "test"
    )

    defect_folders = sorted(
        folder for folder in test_path.iterdir()
        if folder.is_dir() and folder.name != "good"
    )

    if not defect_folders:
        raise FileNotFoundError(
            "No defective test folders found."
        )

    image_extensions = ("*.png", "*.jpg", "*.jpeg")

    image_paths = []

    for extension in image_extensions:
        image_paths.extend(
            defect_folders[0].glob(extension)
        )

    image_paths = sorted(image_paths)

    if not image_paths:
        raise FileNotFoundError(
            "No test images found."
        )

    test_image = image_paths[0]

    print("Testing category:", defect_folders[0].name)

    memory_bank = load_memory_bank()

    anomaly_map, score = detect_anomaly(
        test_image,
        memory_bank
    )

    output_dir = PROJECT_ROOT / "data" / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)

    torch.save(
        anomaly_map,
        output_dir / f"{CATEGORY}_anomaly_map.pt"
    )

    print("\nAnomaly map saved successfully!")


if __name__ == "__main__":
    main()
