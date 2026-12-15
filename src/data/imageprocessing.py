
from pathlib import Path

import numpy as np
import torch
from PIL import Image


# Image dimensions for our initial experiment
IMAGE_SIZE = (256, 256)

# ImageNet normalization values
IMAGENET_MEAN = torch.tensor(
    [0.485, 0.456, 0.406]
).view(3, 1, 1)

IMAGENET_STD = torch.tensor(
    [0.229, 0.224, 0.225]
).view(3, 1, 1)


def preprocess_image(image_path):
    """
    Load and preprocess an industrial inspection image.
    """

    # 1. Load image and convert to RGB
    image = Image.open(image_path).convert("RGB")

    # 2. Resize image
    image = image.resize(
        IMAGE_SIZE,
        Image.Resampling.BILINEAR
    )

    # 3. Convert image to NumPy array
    image_array = np.array(image, dtype=np.float32)

    # 4. Scale pixel values to [0, 1]
    image_array = image_array / 255.0

    # 5. Convert HWC to CHW format
    image_tensor = torch.from_numpy(
        image_array
    ).permute(2, 0, 1)

    # 6. Normalize using ImageNet statistics
    image_tensor = (
        image_tensor - IMAGENET_MEAN
    ) / IMAGENET_STD

    return image_tensor


if __name__ == "__main__":

    image_path = Path(
        "data/MVTecAD/bottle/train/good/000.png"
    )

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    processed_image = preprocess_image(image_path)

    print("PREPROCESSING TEST")
    print("------------------")
    print("Tensor shape:", processed_image.shape)
    print("Data type:", processed_image.dtype)
    print("Minimum value:", processed_image.min().item())
    print("Maximum value:", processed_image.max().item())
    print("Preprocessing successful!")
