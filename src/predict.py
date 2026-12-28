"""Predict the class of a single image using a trained model.

Usage:
    python src/predict.py --image path/to/image.jpg
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

try:
    import tensorflow as tf  # noqa: F401

    TF_AVAILABLE = True
except ImportError:  # pragma: no cover
    TF_AVAILABLE = False

MODEL_DIR = Path("models")


def load_model(model_path: Path):
    if not TF_AVAILABLE:
        raise RuntimeError(
            "tensorflow is required to run predictions. "
            "Install with: pip install tensorflow"
        )
    import tensorflow.keras as keras

    return keras.models.load_model(model_path)


def load_image(image_path: Path, img_size=(32, 32)):
    with Image.open(image_path) as img:
        img = img.convert("RGB").resize(img_size)
    return np.array(img, dtype=np.float32)[None, ...] / 255.0


def predict(
    image_path: str,
    model_path=MODEL_DIR / "image_classifier.keras",
    model_name="image_classifier",
    img_size=(32, 32),
) -> dict[str, Any]:
    model_path = Path(model_path)
    classes_path = MODEL_DIR / f"{model_name}_classes.txt"
    class_names = (
        classes_path.read_text(encoding="utf-8").splitlines()
        if classes_path.exists()
        else None
    )

    model = load_model(model_path)
    x = load_image(Path(image_path), img_size=img_size)

    probs = model.predict(x, verbose=0)[0]
    pred_idx = int(np.argmax(probs))
    pred_class = class_names[pred_idx] if class_names else str(pred_idx)
    confidence = float(probs[pred_idx])

    # Top-3
    top3 = np.argsort(probs)[::-1][:3]
    top3_results = [
        {
            "class": class_names[i] if class_names else str(i),
            "confidence": float(probs[i]),
        }
        for i in top3
    ]

    result: dict[str, Any] = {
        "image": str(image_path),
        "predicted_class": pred_class,
        "confidence": confidence,
        "top3": top3_results,
    }

    print(f"Image: {image_path}")
    print(f"Predicted class: {pred_class} (confidence: {confidence:.4f})")
    print("Top-3:")
    for item in top3_results:
        print(f"  {item['class']}: {item['confidence']:.4f}")

    return result


def main():
    parser = argparse.ArgumentParser(description="Predict the class of an image")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument(
        "--model",
        type=str,
        default=str(MODEL_DIR / "image_classifier.keras"),
        help="Path to saved model (.keras)",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="image_classifier",
        help="Model name stem (for class_names.txt)",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        nargs=2,
        default=[32, 32],
        help="Resize image to W H",
    )
    args = parser.parse_args()

    predict(
        image_path=args.image,
        model_path=Path(args.model),
        model_name=args.model_name,
        img_size=tuple(args.img_size),
    )


if __name__ == "__main__":
    main()
