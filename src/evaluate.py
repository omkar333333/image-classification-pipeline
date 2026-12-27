"""Evaluate a trained model and write reports to reports/.

Loads a saved Keras model, evaluates on the processed test split, and
writes both a machine-readable JSON report and a human-readable summary.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

try:
    import tensorflow as tf

    TF_AVAILABLE = True
except ImportError:  # pragma: no cover
    TF_AVAILABLE = False

MODEL_DIR = Path("models")
PROCESSED_DIR = Path("data/processed")
REPORTS_DIR = Path("reports")


def load_model(model_path: Path):
    if not TF_AVAILABLE:
        raise RuntimeError(
            "tensorflow is required to load/evaluate the model. "
            "Install with: pip install tensorflow"
        )
    import tensorflow.keras as keras

    return keras.models.load_model(model_path)


def load_class_names(model_name="image_classifier"):
    classes_path = MODEL_DIR / f"{model_name}_classes.txt"
    if classes_path.exists():
        return classes_path.read_text(encoding="utf-8").splitlines()
    return None


def evaluate(
    model_path=MODEL_DIR / "image_classifier.keras",
    processed_dir=PROCESSED_DIR,
    reports_dir=REPORTS_DIR,
    model_name="image_classifier",
) -> dict[str, Any]:
    model_path = Path(model_path)
    processed_dir = Path(processed_dir)
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    model = load_model(model_path)

    X_test = np.load(processed_dir / "X_test.npy")
    y_test = np.load(processed_dir / "y_test.npy")

    # Predict
    probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(probs, axis=1)

    # Metrics
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)

    class_names = load_class_names(model_name)
    n_classes = cm.shape[0]
    target_names = (
        class_names if class_names else [str(i) for i in range(n_classes)]
    )

    results: dict[str, Any] = {
        "model": str(model_path),
        "test_loss": float(loss),
        "test_accuracy": float(acc),
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "class_names": target_names,
    }

    # Machine-readable report
    report_path = reports_dir / "evaluation.json"
    report_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Human-readable summary
    lines = [
        f"Model: {model_path}",
        f"Test loss: {loss:.4f}",
        f"Test accuracy: {acc:.4f}",
        "",
        "Classification report:",
        classification_report(y_test, y_pred, target_names=target_names),
        "",
        "Confusion matrix:",
        str(cm),
    ]
    summary_path = reports_dir / "evaluation_summary.txt"
    summary_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"Test accuracy: {acc:.4f} | Test loss: {loss:.4f}")
    print(f"Report written to {report_path}")
    print(f"Summary written to {summary_path}")
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained image classifier")
    parser.add_argument(
        "--model",
        type=str,
        default=str(MODEL_DIR / "image_classifier.keras"),
        help="Path to saved model (.keras)",
    )
    parser.add_argument(
        "--processed-dir",
        type=str,
        default=str(PROCESSED_DIR),
        help="Directory with processed .npy splits",
    )
    parser.add_argument(
        "--reports-dir",
        type=str,
        default=str(REPORTS_DIR),
        help="Directory to write evaluation reports",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="image_classifier",
        help="Model name stem (for class_names.txt)",
    )
    args = parser.parse_args()

    evaluate(
        model_path=Path(args.model),
        processed_dir=Path(args.processed_dir),
        reports_dir=Path(args.reports_dir),
        model_name=args.model_name,
    )


if __name__ == "__main__":
    main()
