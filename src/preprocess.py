"""Preprocess images: resize, normalize, split into train/val/test, save as .npy.

Reads raw images from class subfolders and writes processed NumPy arrays
to data/processed/, matching the splits expected by src/train.py and
src/evaluate.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
DEFAULT_IMG_SIZE = (32, 32)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_images(data_dir: Path, img_size=DEFAULT_IMG_SIZE):
    """Load images from class subfolders.

    Returns (X, y, class_names) where X is float32 NHWC in [0, 1].
    """
    class_names = sorted([d.name for d in data_dir.iterdir() if d.is_dir()])
    class_to_idx = {name: i for i, name in enumerate(class_names)}

    images, labels = [], []
    for class_name in class_names:
        class_dir = data_dir / class_name
        for img_path in sorted(class_dir.iterdir()):
            if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            try:
                with Image.open(img_path) as img:
                    img = img.convert("RGB").resize(img_size)
                    images.append(np.array(img, dtype=np.float32) / 255.0)
                    labels.append(class_to_idx[class_name])
            except Exception as exc:  # skip corrupted/unreadable images
                print(f"Skipping {img_path}: {exc}")

    if not images:
        raise ValueError(f"No valid images found in {data_dir}")

    X = np.stack(images)
    y = np.array(labels, dtype=np.int64)
    return X, y, class_names


def split_data(X, y, train=0.7, val=0.15, test=0.15, seed=42):
    """Shuffle and split into train/val/test."""
    total = train + val + test
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Splits must sum to 1.0, got {total}")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X))
    X, y = X[perm], y[perm]

    n = len(X)
    n_train = int(n * train)
    n_val = int(n * val)

    splits = {
        "train": (X[:n_train], y[:n_train]),
        "val": (X[n_train : n_train + n_val], y[n_train : n_train + n_val]),
        "test": (X[n_train + n_val :], y[n_train + n_val :]),
    }
    return splits


def save_splits(splits, class_names, out_dir=PROCESSED_DIR):
    """Save each split as .npy files and write class_names.txt."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, (X, y) in splits.items():
        np.save(out_dir / f"X_{name}.npy", X)
        np.save(out_dir / f"y_{name}.npy", y)
    (out_dir / "class_names.txt").write_text(
        "\n".join(class_names), encoding="utf-8"
    )
    print(f"Saved processed splits to {out_dir}/")
    for name, (X, y) in splits.items():
        print(f"  {name}: X={X.shape} y={y.shape}")


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess images for the classification pipeline"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=str(RAW_DIR),
        help="Path to raw images (class subfolders)",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        nargs=2,
        default=list(DEFAULT_IMG_SIZE),
        help="Resize images to W H",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(PROCESSED_DIR),
        help="Output directory for processed .npy files",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for splitting"
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    img_size = tuple(args.img_size)

    X, y, class_names = collect_images(data_dir, img_size=img_size)
    splits = split_data(X, y, seed=args.seed)
    save_splits(splits, class_names, out_dir=Path(args.out_dir))


if __name__ == "__main__":
    main()
