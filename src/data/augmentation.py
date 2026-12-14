"""Landmark-level data augmentation for low-resource VSL training folds."""

from dataclasses import dataclass
import numpy as np
from src.features.extractor import (
    NUM_HAND_LANDMARKS,
    RAW_HAND_DIM,
    landmarks_to_feature_vector,
    resample_sequence,
)


@dataclass
class AugmentationConfig:
    """Configuration for landmark-level data augmentation."""

    num_augmented_per_sample: int = 5
    gaussian_jitter_std: float = 0.015
    rotation_max_deg: float = 15.0
    speed_factors: tuple[float, ...] = (0.85, 1.0, 1.15)
    seed: int = 42


def rotate_landmarks_z(coords: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate (21, 3) landmarks around the Z-axis (in-plane camera rotation)."""
    theta = np.deg2rad(angle_deg)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    rot_xy = np.array([[cos_t, -sin_t], [sin_t, cos_t]], dtype=np.float32)
    out = coords.copy()
    out[:, :2] = out[:, :2] @ rot_xy.T
    return out


def augment_sequence(
    sequence: np.ndarray,
    rng: np.random.Generator,
    config: AugmentationConfig,
    include_geometric: bool = True,
) -> np.ndarray:
    """Apply rotation, Gaussian jitter, and temporal speed warping to a (T, D) sequence."""
    target_len = sequence.shape[0]
    angle = float(rng.uniform(-config.rotation_max_deg, config.rotation_max_deg))
    speed = float(rng.choice(config.speed_factors))

    warped_len = max(2, int(round(target_len / speed)))
    warped = resample_sequence(sequence, warped_len)

    augmented_frames = []
    for frame_vec in warped:
        coords = frame_vec[:RAW_HAND_DIM].reshape(NUM_HAND_LANDMARKS, 3).copy()
        if np.any(coords != 0.0):
            coords = rotate_landmarks_z(coords, angle)
            coords += rng.normal(0.0, config.gaussian_jitter_std, size=coords.shape).astype(np.float32)
            augmented_frames.append(
                landmarks_to_feature_vector(
                    coords, normalize=False, include_geometric=include_geometric
                )
            )
        else:
            augmented_frames.append(frame_vec.astype(np.float32))

    stacked = np.stack(augmented_frames, axis=0)
    return resample_sequence(stacked, target_len)


def augment_training_fold(
    X_train: np.ndarray,
    y_train: np.ndarray,
    config: AugmentationConfig | None = None,
    include_geometric: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Expand a training fold (N, T, D) without touching validation/test samples."""
    cfg = config or AugmentationConfig()
    rng = np.random.default_rng(cfg.seed)

    aug_X = [X_train]
    aug_y = [y_train]
    for _ in range(cfg.num_augmented_per_sample):
        batch = np.stack(
            [augment_sequence(seq, rng, cfg, include_geometric=include_geometric) for seq in X_train],
            axis=0,
        )
        aug_X.append(batch)
        aug_y.append(y_train.copy())

    return np.concatenate(aug_X, axis=0), np.concatenate(aug_y, axis=0)

