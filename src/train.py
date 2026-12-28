"""Train a CNN image classifier with MLflow tracking.

Trains on CIFAR-10 by default, or on a local folder of class subfolders
when --data-dir is provided. Logs parameters/metrics to MLflow and saves
the trained Keras model to models/.
"""

from __future__ import annotations

import argparse
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Optional

import numpy as np

try:
    import tensorflow as tf  # noqa: F401
    from tensorflow import keras
    from tensorflow.keras import layers, models

    TF_AVAILABLE = True
except ImportError:  # pragma: no cover - tensorflow may be absent in lint-only envs
    TF_AVAILABLE = False

try:
    import mlflow
    import mlflow.keras

    MLFLOW_AVAILABLE = True
except ImportError:  # pragma: no cover
    MLFLOW_AVAILABLE = False

DEFAULT_EPOCHS = 10
DEFAULT_BATCH_SIZE = 32
DEFAULT_IMG_SIZE = (32, 32)
DEFAULT_NUM_CLASSES = 10
MODEL_DIR = Path("models")


def build_cnn(input_shape=(32, 32, 3), num_classes=10):
    """Build a small CNN for image classification."""
    if not TF_AVAILABLE:
        raise RuntimeError(
            "tensorflow is required to build/train the model. Install with: pip install tensorflow"
        )

    model = models.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.5),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(num_classes, activation="softmax"),
        ]
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def load_cifar10():
    """Load and normalize CIFAR-10."""
    (x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    y_train = y_train.flatten()
    y_test = y_test.flatten()
    return (x_train, y_train), (x_test, y_test)


def load_local_data(data_dir: Path, img_size=DEFAULT_IMG_SIZE):
    """Load images from a directory of class subfolders.

    Expected layout:
        data_dir/
            class_a/
                img1.jpg
            class_b/
                img2.jpg
    """
    from PIL import Image

    class_names = sorted([d.name for d in data_dir.iterdir() if d.is_dir()])
    class_to_idx = {name: i for i, name in enumerate(class_names)}

    images, labels = [], []
    for class_name in class_names:
        class_dir = data_dir / class_name
        for img_path in sorted(class_dir.iterdir()):
            if img_path.suffix.lower() not in {
                ".jpg",
                ".jpeg",
                ".png",
                ".bmp",
                ".webp",
            }:
                continue
            try:
                with Image.open(img_path) as img:
                    img = img.convert("RGB").resize(img_size)
                    images.append(np.array(img, dtype="float32") / 255.0)
                    labels.append(class_to_idx[class_name])
            except Exception as exc:  # skip corrupted/unreadable images
                print(f"Skipping {img_path}: {exc}")

    if not images:
        raise ValueError(f"No valid images found in {data_dir}")

    x = np.stack(images)
    y = np.array(labels, dtype="int64")
    return x, y, class_names


def _nullcontext() -> AbstractContextManager:
    """Fallback context manager when MLflow is unavailable."""

    class _Ctx:
        def __enter__(self):
            return None

        def __exit__(self, *args):
            return False

    return _Ctx()


def train(
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    data_dir: Optional[str] = None,
    model_name: str = "image_classifier",
    experiment: str = "image-classification",
):
    """Train the CNN and log to MLflow. Returns (model, test_accuracy, run_id)."""
    if not TF_AVAILABLE:
        raise RuntimeError("tensorflow is required for training.")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    if MLFLOW_AVAILABLE:
        mlflow.set_experiment(experiment)
        mlflow.autolog(log_models=True)

    # ---- Load data ----
    if data_dir and Path(data_dir).exists():
        print(f"Loading local data from {data_dir}")
        x, y, class_names = load_local_data(Path(data_dir))
        num_classes = len(class_names)
        split = int(0.8 * len(x))
        x_train, x_val = x[:split], x[split:]
        y_train, y_val = y[:split], y[split:]
        x_test, y_test = x_val, y_val  # use val as test for the local flow
        data_source = "local"
    else:
        print("No data directory found; using CIFAR-10.")
        (x_train, y_train), (x_test, y_test) = load_cifar10()
        split = int(0.9 * len(x_train))
        x_val, y_val = x_train[split:], y_train[split:]
        x_train, y_train = x_train[:split], y_train[:split]
        class_names = [str(i) for i in range(DEFAULT_NUM_CLASSES)]
        num_classes = DEFAULT_NUM_CLASSES
        data_source = "cifar10"

    input_shape = tuple(x_train.shape[1:])

    # ---- Train ----
    run_context = mlflow.start_run() if MLFLOW_AVAILABLE else _nullcontext()
    with run_context:
        if MLFLOW_AVAILABLE:
            mlflow.log_params(
                {
                    "epochs": epochs,
                    "batch_size": batch_size,
                    "input_shape": str(input_shape),
                    "num_classes": num_classes,
                    "data_source": data_source,
                }
            )

        model = build_cnn(input_shape=input_shape, num_classes=num_classes)

        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_accuracy", patience=5, restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6
            ),
        ]

        model.fit(
            x_train,
            y_train,
            validation_data=(x_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1,
        )

        # ---- Evaluate ----
        test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
        print(f"Test accuracy: {test_acc:.4f} | Test loss: {test_loss:.4f}")

        if MLFLOW_AVAILABLE:
            mlflow.log_metrics(
                {"test_loss": float(test_loss), "test_accuracy": float(test_acc)}
            )
            mlflow.keras.log_model(model, "model")
            run_id = mlflow.active_run().info.run_id
        else:
            run_id = None

        # ---- Save artifacts ----
        model_path = MODEL_DIR / f"{model_name}.keras"
        model.save(model_path)
        print(f"Model saved to {model_path}")

        classes_path = MODEL_DIR / f"{model_name}_classes.txt"
        classes_path.write_text("\n".join(class_names), encoding="utf-8")

    return model, test_acc, run_id


def main():
    parser = argparse.ArgumentParser(description="Train an image classification CNN")
    parser.add_argument(
        "--epochs", type=int, default=DEFAULT_EPOCHS, help="Number of training epochs"
    )
    parser.add_argument(
        "--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Batch size"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Path to image folder with class subfolders",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="image_classifier",
        help="Saved model filename stem",
    )
    parser.add_argument(
        "--experiment",
        type=str,
        default="image-classification",
        help="MLflow experiment name",
    )
    args = parser.parse_args()

    train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        data_dir=args.data_dir,
        model_name=args.model_name,
        experiment=args.experiment,
    )


if __name__ == "__main__":
    main()
