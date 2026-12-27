"""Basic tests for the image classification pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def test_preprocess_collect_images(tmp_path):
    from src.preprocess import collect_images, split_data

    # Create a fake dataset: 2 classes, 5 images each
    class_names = ["cat", "dog"]
    for cls in class_names:
        cls_dir = tmp_path / "data" / cls
        cls_dir.mkdir(parents=True)
        for i in range(5):
            img = Image.new("RGB", (8, 8), color=(i * 40, 50, 60))
            img.save(cls_dir / f"{i}.png")

    X, y, names = collect_images(tmp_path / "data", img_size=(8, 8))
    assert X.shape == (10, 8, 8, 3)
    assert X.dtype == np.float32
    assert X.min() >= 0.0 and X.max() <= 1.0
    assert len(y) == 10
    assert names == class_names

    splits = split_data(X, y)
    assert set(splits.keys()) == {"train", "val", "test"}
    total = sum(len(v[0]) for v in splits.values())
    assert total == 10


def test_preprocess_save_splits(tmp_path):
    from src.preprocess import collect_images, split_data, save_splits

    class_names = ["a", "b"]
    data_dir = tmp_path / "data"
    for cls in class_names:
        cls_dir = data_dir / cls
        cls_dir.mkdir(parents=True)
        for i in range(4):
            img = Image.new("RGB", (4, 4), color=(i * 60, 30, 40))
            img.save(cls_dir / f"{i}.png")

    X, y, names = collect_images(data_dir, img_size=(4, 4))
    splits = split_data(X, y)
    out_dir = tmp_path / "processed"
    save_splits(splits, names, out_dir=out_dir)

    assert (out_dir / "X_train.npy").exists()
    assert (out_dir / "y_train.npy").exists()
    assert (out_dir / "X_val.npy").exists()
    assert (out_dir / "X_test.npy").exists()
    assert (out_dir / "class_names.txt").exists()

    saved_names = (out_dir / "class_names.txt").read_text().splitlines()
    assert saved_names == names


def test_train_imports_without_tf():
    """src.train should import cleanly even when tensorflow is absent."""
    import src.train as train_mod

    assert train_mod.TF_AVAILABLE in (True, False)
    assert callable(train_mod.build_cnn) or train_mod.TF_AVAILABLE is False


def test_evaluate_module_constants():
    import src.evaluate as eval_mod

    assert eval_mod.MODEL_DIR == Path("models")
    assert eval_mod.PROCESSED_DIR == Path("data/processed")
    assert eval_mod.REPORTS_DIR == Path("reports")


def test_predict_module_constants():
    import src.predict as predict_mod

    assert predict_mod.MODEL_DIR == Path("models")
