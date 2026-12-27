"""FastAPI serving layer for the image classification model.

Endpoints:
    GET  /health   - service + model health
    POST /predict  - upload an image, get predicted class + confidence

Run:
    uvicorn api.main:app --reload
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image

try:
    import tensorflow as tf

    TF_AVAILABLE = True
except ImportError:  # pragma: no cover
    TF_AVAILABLE = False

MODEL_DIR = Path("models")
DEFAULT_MODEL_NAME = "image_classifier"
DEFAULT_IMG_SIZE = (32, 32)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

app = FastAPI(
    title="Image Classification API",
    description="Serve predictions from a trained CNN image classifier.",
    version="0.1.0",
)

_model: Any = None
_class_names: list[str] | None = None
_model_path: Path | None = None


def _load_model(model_path: Path):
    if not TF_AVAILABLE:
        raise RuntimeError(
            "tensorflow is required to serve predictions. "
            "Install with: pip install tensorflow"
        )
    import tensorflow.keras as keras

    return keras.models.load_model(model_path)


def _load_class_names(model_name: str):
    classes_path = MODEL_DIR / f"{model_name}_classes.txt"
    if classes_path.exists():
        return classes_path.read_text(encoding="utf-8").splitlines()
    return None


@app.on_event("startup")
def _startup() -> None:
    global _model, _class_names, _model_path
    model_path = MODEL_DIR / f"{DEFAULT_MODEL_NAME}.keras"
    if model_path.exists():
        try:
            _model = _load_model(model_path)
            _model_path = model_path
            _class_names = _load_class_names(DEFAULT_MODEL_NAME)
            print(f"Loaded model from {model_path}")
        except Exception as exc:  # pragma: no cover - model load failure
            print(f"Failed to load model: {exc}")
    else:
        print(
            f"No model found at {model_path}. Train one first: python src/train.py"
        )


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok" if _model is not None else "model_not_loaded",
        "model": str(_model_path) if _model_path else None,
        "tensorflow": TF_AVAILABLE,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict[str, Any]:
    if _model is None:
        raise HTTPException(
            status_code=503, detail="Model not loaded. Train a model first."
        )

    ext = Path(file.filename or "").suffix.lower()
    if ext not in IMAGE_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext}")

    try:
        contents = await file.read()
        with Image.open(io.BytesIO(contents)) as img:
            img = img.convert("RGB").resize(DEFAULT_IMG_SIZE)
            x = np.array(img, dtype=np.float32)[None, ...] / 255.0
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to read image: {exc}")

    probs = _model.predict(x, verbose=0)[0]
    pred_idx = int(np.argmax(probs))
    class_names = _class_names or [str(i) for i in range(len(probs))]

    top3 = np.argsort(probs)[::-1][:3]
    top3_results = [
        {"class": class_names[i], "confidence": float(probs[i])} for i in top3
    ]

    return {
        "predicted_class": class_names[pred_idx],
        "confidence": float(probs[pred_idx]),
        "top3": top3_results,
    }


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
