"""Unit tests for landmark-level data augmentation (Pose + 2 Hands)."""

import numpy as np
from src.data.augmentation import AugmentationConfig, augment_training_fold


def test_augment_training_fold_expands_samples_preserving_shape() -> None:
    rng = np.random.default_rng(123)
    X = rng.normal(size=(4, 30, 249)).astype(np.float32)
    y = np.array([0, 0, 1, 1], dtype=np.int64)

    cfg = AugmentationConfig(num_augmented_per_sample=3, seed=42)
    X_aug, y_aug = augment_training_fold(X, y, config=cfg, include_geometric=True, use_pose=True)

    assert X_aug.shape == (4 * 4, 30, 249)
    assert y_aug.shape == (4 * 4,)
    assert np.array_equal(X_aug[:4], X)
