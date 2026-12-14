"""Unit tests for landmark normalization, geometric features, and sequence resampling."""

import numpy as np
from src.features.extractor import (
    ExtractorConfig,
    LandmarkExtractor,
    compute_hand_geometric_features,
    landmarks_to_feature_vector,
    normalize_hand_landmarks,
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


def test_feature_vector_dimensions() -> None:
    coords = np.random.default_rng(7).normal(size=(21, 3)).astype(np.float32)
    geom = compute_hand_geometric_features(coords)
    assert geom.shape == (20,)

    vec = landmarks_to_feature_vector(coords, normalize=True, include_geometric=True)
    assert vec.shape == (83,)

    extractor = LandmarkExtractor(ExtractorConfig(max_num_hands=1, include_geometric_features=True))
    assert extractor.feature_dim == 83


def test_resample_sequence_shape() -> None:
    seq = np.arange(10 * 83, dtype=np.float32).reshape(10, 83)
    resampled = resample_sequence(seq, target_length=30)
    assert resampled.shape == (30, 83)
    assert np.allclose(resampled[0], seq[0])
    assert np.allclose(resampled[-1], seq[-1])
