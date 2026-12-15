"""Unit tests for Pose + Hand landmark normalization, geometric features, and resampling."""

import numpy as np
from src.features.extractor import (
    ExtractorConfig,
    LandmarkExtractor,
    compute_hand_geometric_features,
    compute_pose_geometric_features,
    landmarks_to_feature_vector,
    normalize_hand_landmarks,
    normalize_pose_landmarks,
    pose_to_feature_vector,
    resample_sequence,
)


def test_normalize_hand_landmarks_translation_and_scale_invariance() -> None:
    rng = np.random.default_rng(42)
    base = rng.normal(size=(21, 3)).astype(np.float32)
    base[0] = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    base[9] = np.array([0.0, 2.0, 0.0], dtype=np.float32)

    shifted_scaled = base * 3.5 + np.array([10.0, -5.0, 2.0], dtype=np.float32)
    norm_base = normalize_hand_landmarks(base)
    norm_transformed = normalize_hand_landmarks(shifted_scaled)

    assert np.allclose(norm_base[0], 0.0, atol=1e-6)
    assert np.isclose(np.linalg.norm(norm_base[9]), 1.0, atol=1e-6)
    assert np.allclose(norm_base, norm_transformed, atol=1e-5)


def test_normalize_pose_landmarks_translation_and_scale_invariance() -> None:
    rng = np.random.default_rng(99)
    base = rng.normal(size=(25, 3)).astype(np.float32)
    base[11] = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
    base[12] = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    shifted_scaled = base * 2.5 + np.array([4.0, -3.0, 1.0], dtype=np.float32)
    norm_base = normalize_pose_landmarks(base)
    norm_transformed = normalize_pose_landmarks(shifted_scaled)

    shoulder_mid = 0.5 * (norm_base[11] + norm_base[12])
    assert np.allclose(shoulder_mid, 0.0, atol=1e-6)
    assert np.isclose(np.linalg.norm(norm_base[11] - norm_base[12]), 1.0, atol=1e-6)
    assert np.allclose(norm_base, norm_transformed, atol=1e-5)


def test_feature_vector_dimensions() -> None:
    hand_coords = np.random.default_rng(7).normal(size=(21, 3)).astype(np.float32)
    assert compute_hand_geometric_features(hand_coords).shape == (20,)
    assert landmarks_to_feature_vector(hand_coords, normalize=True, include_geometric=True).shape == (83,)

    pose_coords = np.random.default_rng(8).normal(size=(25, 3)).astype(np.float32)
    assert compute_pose_geometric_features(pose_coords).shape == (8,)
    assert pose_to_feature_vector(pose_coords, normalize=True, include_geometric=True).shape == (83,)

    extractor = LandmarkExtractor(
        ExtractorConfig(use_pose=True, max_num_hands=2, include_geometric_features=True)
    )
    assert extractor.feature_dim == 249


def test_resample_sequence_shape() -> None:
    seq = np.arange(10 * 249, dtype=np.float32).reshape(10, 249)
    resampled = resample_sequence(seq, target_length=30)
    assert resampled.shape == (30, 249)
    assert np.allclose(resampled[0], seq[0])
    assert np.allclose(resampled[-1], seq[-1])
