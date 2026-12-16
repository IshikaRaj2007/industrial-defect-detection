from pathlib import Path

DATASET_PATH = Path("data/MVTecAD")

categories = ["bottle", "metal_nut", "tile"]

for category in categories:
    category_path = DATASET_PATH / category

    train_path = category_path / "train" / "good"
    test_path = category_path / "test"
    ground_truth_path = category_path / "ground_truth"

    train_images = list(train_path.glob("*.png"))
    test_images = list(test_path.glob("*/*.png"))
    masks = list(ground_truth_path.glob("*/*.png"))

    print(f"\nCategory: {category}")
    print("Training images:", len(train_images))
    print("Testing images:", len(test_images))
    print("Ground truth masks:", len(masks))

    if not train_path.exists() or not test_path.exists():
        print("ERROR: Dataset folder missing!")
    else:
        print("Dataset structure: OK")