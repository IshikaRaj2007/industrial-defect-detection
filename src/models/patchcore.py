
from pathlib import Path
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
from tqdm import tqdm


# -----------------------------------------
# 1. Configuration
# -----------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CATEGORY = "metal_nut"
IMAGE_SIZE = 256
SAMPLE_RATIO = 0.10

DEVICE = torch.device("cpu")

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "MVTecAD"
    / CATEGORY
    / "train"
    / "good"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / f"{CATEGORY}_memory_bank.pt"
)

print("Device:", DEVICE)
print("Dataset:", DATASET_PATH)


# -----------------------------------------
# 2. Image preprocessing
# -----------------------------------------

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# -----------------------------------------
# 3. Load pretrained backbone
# -----------------------------------------

weights = models.Wide_ResNet50_2_Weights.DEFAULT

backbone = models.wide_resnet50_2(
    weights=weights
).to(DEVICE)

backbone.eval()

features = {}

def save_layer(name):
    def hook(module, input, output):
        features[name] = output
    return hook


backbone.layer2.register_forward_hook(
    save_layer("layer2")
)

backbone.layer3.register_forward_hook(
    save_layer("layer3")
)


# -----------------------------------------
# 4. Extract patch embeddings
# -----------------------------------------

def extract_patch_features(image_tensor):

    features.clear()

    with torch.no_grad():
        _ = backbone(image_tensor.to(DEVICE))

    layer2_features = features["layer2"]
    layer3_features = features["layer3"]

    # Align both feature maps spatially
    layer2_features = F.interpolate(
        layer2_features,
        size=layer3_features.shape[-2:],
        mode="bilinear",
        align_corners=False
    )

    # Combine the two feature maps
    combined = torch.cat(
        [layer2_features, layer3_features],
        dim=1
    )

    # Convert spatial locations into patch vectors
    patch_features = combined.squeeze(0)
    patch_features = patch_features.permute(1, 2, 0)
    patch_features = patch_features.reshape(-1, patch_features.shape[-1])

    return patch_features.cpu()


# -----------------------------------------
# 5. Build memory bank
# -----------------------------------------

def build_memory_bank():

    image_paths = sorted(
        list(DATASET_PATH.glob("*.png"))
        + list(DATASET_PATH.glob("*.jpg"))
        + list(DATASET_PATH.glob("*.jpeg"))
    )

    if not image_paths:
        raise FileNotFoundError(
            f"No training images found in: {DATASET_PATH}"
        )

    all_features = []

    print("\nExtracting normal training features...")

    for image_path in tqdm(image_paths):

        image = Image.open(image_path).convert("RGB")
        image_tensor = transform(image).unsqueeze(0)

        patch_features = extract_patch_features(image_tensor)

        all_features.append(patch_features)

    all_features = torch.cat(all_features, dim=0)

    print("\nTotal patch embeddings:", len(all_features))

    # Initial random subset for a manageable baseline
    sample_count = max(
        1,
        int(len(all_features) * SAMPLE_RATIO)
    )

    generator = torch.Generator().manual_seed(42)

    indices = torch.randperm(
        len(all_features),
        generator=generator
    )[:sample_count]

    memory_bank = all_features[indices].contiguous()

    # Save memory bank
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.save(memory_bank, OUTPUT_PATH)

    print("\nMemory bank created successfully!")
    print("Memory bank shape:", memory_bank.shape)
    print("Saved at:", OUTPUT_PATH)


# -----------------------------------------
# 6. Run
# -----------------------------------------

if __name__ == "__main__":
    build_memory_bank()
