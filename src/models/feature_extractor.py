
import torch
import torchvision.models as models

from torchvision.models.feature_extraction import (
    create_feature_extractor
)

from src.data.imageprocessing import preprocess_image

# ----------------------------------
# 1. Device configuration
# ----------------------------------

device = torch.device("cpu")

print("Using device:", device)

# ----------------------------------
# 2. Load pretrained Wide ResNet-50-2
# ----------------------------------

weights = models.Wide_ResNet50_2_Weights.DEFAULT

backbone = models.wide_resnet50_2(weights=weights)

backbone = backbone.to(device)
backbone.eval()

# ----------------------------------
# 3. Select intermediate layers
# ----------------------------------

return_nodes = {
    "layer2": "layer2_features",
    "layer3": "layer3_features"
}

feature_extractor = create_feature_extractor(
    backbone,
    return_nodes=return_nodes
)

feature_extractor.eval()

# ----------------------------------
# 4. Load a sample image
# ----------------------------------

image_path = (
    "data/MVTecAD/bottle/train/good/000.png"
)

image_tensor = preprocess_image(image_path)

# Add batch dimension
image_tensor = image_tensor.unsqueeze(0)

image_tensor = image_tensor.to(device)

# ----------------------------------
# 5. Extract features
# ----------------------------------

with torch.no_grad():

    features = feature_extractor(image_tensor)

# ----------------------------------
# 6. Display feature information
# ----------------------------------

print("\nFEATURE EXTRACTION RESULTS")
print("--------------------------")

for layer_name, feature_map in features.items():

    print(f"\n{layer_name}")
    print("Shape:", feature_map.shape)
    print("Data type:", feature_map.dtype)
    print("Minimum:", feature_map.min().item())
    print("Maximum:", feature_map.max().item())

print("\nFeature extraction completed!")