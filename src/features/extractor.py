"""Landmark extraction and geometric normalization using MediaPipe Tasks (v1.4+)."""

from dataclasses import dataclass
from pathlib import Path
import numpy as np

NUM_HAND_LANDMARKS = 21
RAW_HAND_DIM = NUM_HAND_LANDMARKS * 3  # (x, y, z) per landmark

# Finger tip indices in MediaPipe 21-point hand topology
FINGERTIP_INDICES = (4, 8, 12, 16, 20)

# Consecutive joint triplets (a, b, c) for computing finger flexion angles at joint b
FINGER_ANGLE_TRIPLETS = (
    (0, 1, 2), (1, 2, 3), (2, 3, 4),        # Thumb
    (0, 5, 6), (5, 6, 7), (6, 7, 8),        # Index
    (0, 9, 10), (9, 10, 11), (10, 11, 12),  # Middle
    (0, 13, 14), (13, 14, 15), (14, 15, 16),# Ring
    (0, 17, 18), (17, 18, 19), (18, 19, 20),# Pinky
)


@dataclass
class ExtractorConfig:
    """Configuration for MediaPipe Tasks landmark extraction."""

    hand_model_path: str = "checkpoints/hand_landmarker.task"
    max_num_hands: int = 1
    min_detection_confidence: float = 0.5
    sequence_length: int = 30
    normalize_landmarks: bool = True
    include_geometric_features: bool = True


def normalize_hand_landmarks(coords: np.ndarray) -> np.ndarray:
    """Translate origin to wrist (0) and scale by wrist-to-middle-MCP (9) distance.

    Args:
        coords: Array of shape (21, 3).

    Returns:
        Normalized array of shape (21, 3).
    """
    if coords.shape != (NUM_HAND_LANDMARKS, 3):
        raise ValueError(f"Expected shape (21, 3), got {coords.shape}")
    centered = coords - coords[0:1, :]
    scale = float(np.linalg.norm(centered[9]))
    if scale < 1e-6:
        return centered.astype(np.float32)
    return (centered / scale).astype(np.float32)


def compute_hand_geometric_features(norm_coords: np.ndarray) -> np.ndarray:
    """Compute fingertip distances from wrist and 15 finger joint angles.

    Args:
        norm_coords: Normalized landmark coordinates of shape (21, 3).

    Returns:
        1D feature vector of shape (20,): 5 fingertip distances + 15 joint angles (radians).
    """
    tip_dists = [float(np.linalg.norm(norm_coords[idx])) for idx in FINGERTIP_INDICES]

    angles = []
    for a, b, c in FINGER_ANGLE_TRIPLETS:
        v1 = norm_coords[a] - norm_coords[b]
        v2 = norm_coords[c] - norm_coords[b]
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 < 1e-6 or n2 < 1e-6:
            angles.append(0.0)
        else:
            cos_theta = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
            angles.append(float(np.arccos(cos_theta)))

    return np.array(tip_dists + angles, dtype=np.float32)


def landmarks_to_feature_vector(
    coords: np.ndarray,
    normalize: bool = True,
    include_geometric: bool = True,
) -> np.ndarray:
    """Convert (21, 3) hand landmarks into a flat feature vector."""
    processed = normalize_hand_landmarks(coords) if normalize else coords.astype(np.float32)
    parts = [processed.reshape(-1)]
    if include_geometric:
        parts.append(compute_hand_geometric_features(processed))
    return np.concatenate(parts, axis=0).astype(np.float32)


def resample_sequence(sequence: np.ndarray, target_length: int) -> np.ndarray:
    """Temporally resample a (T, D) sequence to (target_length, D) via linear index sampling."""
    if sequence.ndim != 2:
        raise ValueError(f"Expected 2D sequence (T, D), got shape {sequence.shape}")
    if len(sequence) == 0:
        raise ValueError("Cannot resample an empty sequence.")
    if len(sequence) == target_length:
        return sequence.astype(np.float32)
    indices = np.linspace(0, len(sequence) - 1, target_length)
    low = np.floor(indices).astype(int)
    high = np.ceil(indices).astype(int)
    alpha = (indices - low)[:, None].astype(np.float32)
    return ((1.0 - alpha) * sequence[low] + alpha * sequence[high]).astype(np.float32)


class LandmarkExtractor:
    """Extract and normalize hand landmarks using MediaPipe Tasks HandLandmarker (>= 1.0)."""

    def __init__(self, config: ExtractorConfig | None = None) -> None:
        self.config = config or ExtractorConfig()
        self._landmarker = None

    @property
    def feature_dim(self) -> int:
        """Total output feature dimension per frame."""
        base = RAW_HAND_DIM * self.config.max_num_hands
        if self.config.include_geometric_features:
            base += (len(FINGERTIP_INDICES) + len(FINGER_ANGLE_TRIPLETS)) * self.config.max_num_hands
        return base

    def _get_landmarker(self):
        """Lazily initialize MediaPipe Tasks HandLandmarker."""
        if self._landmarker is not None:
            return self._landmarker

        model_path = Path(self.config.hand_model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"MediaPipe HandLandmarker model not found at '{model_path}'. "
                "Download 'hand_landmarker.task' from MediaPipe Tasks and place it there."
            )

        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=self.config.max_num_hands,
            min_hand_detection_confidence=self.config.min_detection_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        return self._landmarker

    def extract_frame(self, rgb_frame: np.ndarray) -> np.ndarray:
        """Extract normalized hand landmark + geometric features from a single RGB frame."""
        import mediapipe as mp

        landmarker = self._get_landmarker()
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_frame))
        result = landmarker.detect(mp_image)

        per_hand_dim = RAW_HAND_DIM + (
            len(FINGERTIP_INDICES) + len(FINGER_ANGLE_TRIPLETS)
            if self.config.include_geometric_features
            else 0
        )
        output = np.zeros(per_hand_dim * self.config.max_num_hands, dtype=np.float32)

        for idx, hand_lms in enumerate(result.hand_landmarks[: self.config.max_num_hands]):
            coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_lms], dtype=np.float32)
            vec = landmarks_to_feature_vector(
                coords,
                normalize=self.config.normalize_landmarks,
                include_geometric=self.config.include_geometric_features,
            )
            start = idx * per_hand_dim
            output[start : start + per_hand_dim] = vec

        return output

    def extract_sequence(self, rgb_frames: list[np.ndarray]) -> np.ndarray:
        """Extract and temporally resample landmarks to (sequence_length, feature_dim)."""
        if not rgb_frames:
            return np.zeros((self.config.sequence_length, self.feature_dim), dtype=np.float32)
        frame_vectors = np.stack([self.extract_frame(frame) for frame in rgb_frames], axis=0)
        return resample_sequence(frame_vectors, self.config.sequence_length)

    def close(self) -> None:
        """Release MediaPipe landmarker resources."""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
