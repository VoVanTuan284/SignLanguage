"""Landmark-level data augmentation for Pose + Hand sequences."""

from dataclasses import dataclass
import numpy as np
from src.features.extractor import (
    NUM_HAND_LANDMARKS,
    NUM_UPPER_POSE_LANDMARKS,
    POSE_GEOM_DIM,
    RAW_HAND_DIM,
    RAW_POSE_DIM,
    landmarks_to_feature_vector,
    pose_to_feature_vector,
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
    """Rotate (N, 3) landmarks around the Z-axis (in-plane camera rotation)."""
    theta = np.deg2rad(angle_deg)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    rot_xy = np.array([[cos_t, -sin_t], [sin_t, cos_t]], dtype=np.float32)
    out = coords.copy()
    out[:, :2] = out[:, :2] @ rot_xy.T
    return out


def _augment_block(
    block_slice: np.ndarray,
    raw_dim: int,
    num_points: int,
    angle: float,
    rng: np.random.Generator,
    jitter_std: float,
    to_vec_fn,
    include_geometric: bool,
) -> np.ndarray:
    coords = block_slice[:raw_dim].reshape(num_points, 3).copy()
    if not np.any(coords != 0.0):
        return block_slice.astype(np.float32)
    coords = rotate_landmarks_z(coords, angle)
    coords += rng.normal(0.0, jitter_std, size=coords.shape).astype(np.float32)
    return to_vec_fn(coords, normalize=False, include_geometric=include_geometric)


def augment_sequence(
    sequence: np.ndarray,
    rng: np.random.Generator,
    config: AugmentationConfig,
    include_geometric: bool = True,
    use_pose: bool = True,
) -> np.ndarray:
    """Apply rotation, Gaussian jitter, and temporal speed warping to a (T, D) sequence."""
    target_len = sequence.shape[0]
    angle = float(rng.uniform(-config.rotation_max_deg, config.rotation_max_deg))
    speed = float(rng.choice(config.speed_factors))

    warped_len = max(2, int(round(target_len / speed)))
    warped = resample_sequence(sequence, warped_len)

    pose_dim = (RAW_POSE_DIM + (POSE_GEOM_DIM if include_geometric else 0)) if use_pose else 0
    per_hand_dim = RAW_HAND_DIM + (20 if include_geometric else 0)
    num_hands = max(0, (sequence.shape[1] - pose_dim) // per_hand_dim)

    augmented_frames = []
    for frame_vec in warped:
        parts = []
        offset = 0
        if use_pose:
            parts.append(
                _augment_block(
                    frame_vec[0:pose_dim],
                    RAW_POSE_DIM,
                    NUM_UPPER_POSE_LANDMARKS,
                    angle,
                    rng,
                    config.gaussian_jitter_std,
                    pose_to_feature_vector,
                    include_geometric,
                )
            )
            offset = pose_dim

        for h_idx in range(num_hands):
            start = offset + h_idx * per_hand_dim
            parts.append(
                _augment_block(
                    frame_vec[start : start + per_hand_dim],
                    RAW_HAND_DIM,
                    NUM_HAND_LANDMARKS,
                    angle,
                    rng,
                    config.gaussian_jitter_std,
                    landmarks_to_feature_vector,
                    include_geometric,
                )
            )
        augmented_frames.append(np.concatenate(parts, axis=0))

    stacked = np.stack(augmented_frames, axis=0)
    return resample_sequence(stacked, target_len)


def augment_training_fold(
    X_train: np.ndarray,
    y_train: np.ndarray,
    config: AugmentationConfig | None = None,
    include_geometric: bool = True,
    use_pose: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Expand a training fold (N, T, D) without touching validation/test samples."""
    cfg = config or AugmentationConfig()
    rng = np.random.default_rng(cfg.seed)

    aug_X = [X_train]
    aug_y = [y_train]
    for _ in range(cfg.num_augmented_per_sample):
        batch = np.stack(
            [
                augment_sequence(
                    seq, rng, cfg, include_geometric=include_geometric, use_pose=use_pose
                )
                for seq in X_train
            ],
            axis=0,
        )
        aug_X.append(batch)
        aug_y.append(y_train.copy())

    return np.concatenate(aug_X, axis=0), np.concatenate(aug_y, axis=0)
