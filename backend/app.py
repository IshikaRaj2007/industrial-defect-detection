
from pathlib import Path
import base64
import io
import json
import tempfile
from functools import lru_cache

import numpy as np
import torch
from PIL import Image

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from src.models.anomaly_detector import detect_anomaly


# -----------------------------------------
# 1. Application configuration
# -----------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "experiments"

CATEGORIES = ["bottle", "metal_nut", "tile"]

IMAGE_SIZE = 256

# Category-specific image classification thresholds
CLASSIFICATION_THRESHOLDS = {
    "bottle": 30.6609,
    "metal_nut": 35.0062,
    "tile": 29.5206
}

app = FastAPI(
    title="Industrial Defect Detection API",
    description="PatchCore-based industrial anomaly detection",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# -----------------------------------------
# 2. Load category-specific memory banks
# -----------------------------------------

@lru_cache(maxsize=3)
def load_category_memory_bank(category: str):

    if category not in CATEGORIES:
        raise ValueError("Unsupported category")

    memory_bank_path = (
        PROCESSED_DIR / f"{category}_memory_bank.pt"
    )

    if not memory_bank_path.exists():
        raise FileNotFoundError(
            f"Memory bank not found: {memory_bank_path}"
        )

    memory_bank = torch.load(
        memory_bank_path,
        map_location="cpu"
    )

    return memory_bank.float()


# -----------------------------------------
# 3. Convert anomaly map into a heatmap
# -----------------------------------------

def create_heatmap_base64(anomaly_map):

    minimum = float(anomaly_map.min())
    maximum = float(anomaly_map.max())

    if maximum - minimum < 1e-8:
        normalized = np.zeros_like(
            anomaly_map,
            dtype=np.float32
        )
    else:
        normalized = (
            (anomaly_map - minimum) /
            (maximum - minimum)
        )

    # Red-yellow heatmap
    red = np.clip(normalized * 2, 0, 1)
    green = np.clip((normalized - 0.25) * 2, 0, 1)
    blue = np.zeros_like(normalized)

    rgb = np.stack(
        [red, green, blue],
        axis=-1
    )

    rgb = (rgb * 255).astype(np.uint8)

    image = Image.fromarray(rgb, mode="RGB")

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    return base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")


# -----------------------------------------
# 4. Basic API routes
# -----------------------------------------

@app.get("/")
def home():

    return {
        "message": "Industrial Defect Detection API is running",
        "status": "online",
        "categories": CATEGORIES
    }


@app.get("/health")
def health():

    return {
        "status": "healthy"
    }


@app.get("/categories")
def get_categories():

    return {
        "categories": CATEGORIES
    }


# -----------------------------------------
# 5. Analytics endpoint
# -----------------------------------------

@app.get("/analytics")
def get_analytics():

    analytics_data = {}

    for category in CATEGORIES:

        metrics_path = (
            RESULTS_DIR / f"{category}_metrics.json"
        )

        if not metrics_path.exists():
            raise HTTPException(
                status_code=404,
                detail=f"Evaluation metrics not found for {category}"
            )

        try:
            with open(metrics_path, "r") as file:
                metrics = json.load(file)

        except (json.JSONDecodeError, OSError):
            raise HTTPException(
                status_code=500,
                detail=f"Could not read evaluation metrics for {category}"
            )

        analytics_data[category] = metrics

    return {
        "success": True,
        "categories": analytics_data
    }


# -----------------------------------------
# 6. Image prediction endpoint
# -----------------------------------------

@app.post("/predict")
async def predict(
    category: str = Form(...),
    file: UploadFile = File(...)
):

    if category not in CATEGORIES:
        raise HTTPException(
            status_code=400,
            detail="Invalid category. Choose bottle, metal_nut or tile."
        )

    if file.content_type not in [
        "image/png",
        "image/jpeg",
        "image/jpg"
    ]:
        raise HTTPException(
            status_code=400,
            detail="Please upload a PNG or JPEG image."
        )

    contents = await file.read()

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty."
        )

    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Image must be smaller than 10 MB."
        )

    try:
        image = Image.open(io.BytesIO(contents))
        image.verify()

    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Invalid image file."
        )

    memory_bank_path = (
        PROCESSED_DIR / f"{category}_memory_bank.pt"
    )

    if not memory_bank_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Memory bank for {category} was not found."
        )

    try:
        memory_bank = load_category_memory_bank(category)

        suffix = (
            ".png"
            if file.content_type == "image/png"
            else ".jpg"
        )

        with tempfile.NamedTemporaryFile(
            suffix=suffix,
            delete=False
        ) as temp_file:

            temp_file.write(contents)
            temp_path = Path(temp_file.name)

        try:
            anomaly_map, image_score = detect_anomaly(
                temp_path,
                memory_bank
            )

        finally:
            temp_path.unlink(missing_ok=True)

        anomaly_map = (
            anomaly_map.detach()
            .cpu()
            .numpy()
            .squeeze()
        )

        heatmap = create_heatmap_base64(anomaly_map)

        # -----------------------------------------
        # 7. Image-level classification
        # -----------------------------------------

        anomaly_score = float(image_score)

        threshold = CLASSIFICATION_THRESHOLDS[category]

        classification = (
            "DEFECTIVE"
            if anomaly_score >= threshold
            else "NORMAL"
        )

        return {
            "success": True,
            "category": category,
            "anomaly_score": anomaly_score,
            "classification": classification,
            "threshold": threshold,
            "heatmap": heatmap,
            "image_size": IMAGE_SIZE,
            "message": "Analysis completed successfully."
        }

    except FileNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail=str(error)
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )
