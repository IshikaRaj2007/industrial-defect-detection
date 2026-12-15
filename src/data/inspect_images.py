
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt

DATASET_PATH = Path("data/MVTecAD")

categories = ["bottle", "metal_nut", "tile"]

for category in categories:

    category_path = DATASET_PATH / category

    # Select one normal training image
    normal_path = next(
        (category_path / "train" / "good").glob("*.png")
    )

    # Select one defective test image
    defect_folders = [
        folder for folder in (category_path / "test").iterdir()
        if folder.is_dir() and folder.name != "good"
    ]

    defect_path = next(
        defect_folders[0].glob("*.png")
    )

    normal_image = Image.open(normal_path).convert("RGB")
    defect_image = Image.open(defect_path).convert("RGB")

    print(f"\nCategory: {category}")
    print("Normal image size:", normal_image.size)
    print("Defective image size:", defect_image.size)
    print("Defect type:", defect_path.parent.name)

    # Display images
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))

    axes[0].imshow(normal_image)
    axes[0].set_title("Normal Image")

    axes[1].imshow(defect_image)
    axes[1].set_title("Defective Image")

    for ax in axes:
        ax.axis("off")

    plt.suptitle(category)
    plt.tight_layout()
    plt.show()
