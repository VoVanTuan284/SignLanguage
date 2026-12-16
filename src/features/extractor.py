"""Landmark extraction and geometric normalization using MediaPipe Tasks (v1.4+)."""

from dataclasses import dataclass
from pathlib import Path
import numpy as np

NUM_HAND_LANDMARKS = 21
RAW_HAND_DIM = NUM_HAND_LANDMARKS * 3  # (x, y, z) per landmark

NUM_UPPER_POSE_LANDMARKS = 25  # MediaPipe Pose indices 0..24 (face, torso, arms)
RAW_POSE_DIM = NUM_UPPER_POSE_LANDMARKS * 3

FINGERTIP_INDICES = (4, 8, 12, 16, 20)

FINGER_ANGLE_TRIPLETS = (
    (0, 1, 2), (1, 2, 3), (2, 3, 4),         # Thumb
    (0, 5, 6), (5, 6, 7), (6, 7, 8),         # Index
    (0, 9, 10), (9, 10, 11), (10, 11, 12),   # Middle
    (0, 13, 14), (13, 14, 15), (14, 15, 16), # Ring
    (0, 17, 18), (17, 18, 19), (18, 19, 20), # Pinky
)

# Arm flexion & shoulder abduction triplets on MediaPipe Pose (0..24)
POSE_ANGLE_TRIPLETS = (
    (11, 13, 15),  # Left elbow
    (12, 14, 16),  # Right elbow
    (13, 11, 12),  # Left shoulder
    (14, 12, 11),  # Right shoulder
)
POSE_GEOM_DIM = 8  # 4 arm angles + 4 wrist-to-head/shoulder-center distances


@dataclass
class ExtractorConfig:
    """Configuration for MediaPipe Tasks Pose + Hand landmark extraction."""

    hand_model_path: str = "checkpoints/hand_landmarker.task"
    pose_model_path: str = "checkpoints/pose_landmarker_lite.task"
    use_pose: bool = True
    max_num_hands: int = 2
    min_detection_confidence: float = 0.5
    sequence_length: int = 30
    normalize_landmarks: bool = True
    include_geometric_features: bool = True


def _joint_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Compute interior angle (radians) at vertex b formed by points a-b-c."""
    v1 = a - b
    v2 = c - b
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_theta = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(np.arccos(cos_theta))


def normalize_hand_landmarks(coords: np.ndarray) -> np.ndarray:
    """Translate origin to wrist (0) and scale by wrist-to-middle-MCP (9) distance."""
    if coords.shape != (NUM_HAND_LANDMARKS, 3):
        raise ValueError(f"Expected shape (21, 3), got {coords.shape}")
    centered = coords - coords[0:1, :]
    scale = float(np.linalg.norm(centered[9]))
    if scale < 1e-6:
        return centered.astype(np.float32)
    return (centered / scale).astype(np.float32)


def normalize_pose_landmarks(coords: np.ndarray) -> np.ndarray:
    """Translate origin to shoulder midpoint (11, 12) and scale by shoulder width."""
    if coords.shape != (NUM_UPPER_POSE_LANDMARKS, 3):
        raise ValueError(f"Expected shape (25, 3), got {coords.shape}")
    shoulder_center = 0.5 * (coords[11:12, :] + coords[12:13, :])
    centered = coords - shoulder_center
    scale = float(np.linalg.norm(coords[11] - coords[12]))
    if scale < 1e-6:
        return centered.astype(np.float32)
    return (centered / scale).astype(np.float32)


def compute_hand_geometric_features(norm_coords: np.ndarray) -> np.ndarray:
    """Compute 5 fingertip distances from wrist and 15 finger joint angles."""
    tip_dists = [float(np.linalg.norm(norm_coords[idx])) for idx in FINGERTIP_INDICES]
    angles = [_joint_angle(norm_coords[a], norm_coords[b], norm_coords[c]) for a, b, c in FINGER_ANGLE_TRIPLETS]
    return np.array(tip_dists + angles, dtype=np.float32)


def compute_pose_geometric_features(norm_coords: np.ndarray) -> np.ndarray:
    """Compute 4 arm/shoulder angles and 4 wrist-to-nose/shoulder-center distances."""
    angles = [_joint_angle(norm_coords[a], norm_coords[b], norm_coords[c]) for a, b, c in POSE_ANGLE_TRIPLETS]
    # In normalized pose coordinates, origin (0, 0, 0) is shoulder center and index 0 is nose
    wrist_dists = [
        float(np.linalg.norm(norm_coords[15])),
        float(np.linalg.norm(norm_coords[16])),
        float(np.linalg.norm(norm_coords[15] - norm_coords[0])),
        float(np.linalg.norm(norm_coords[16] - norm_coords[0])),
    ]
    return np.array(angles + wrist_dists, dtype=np.float32)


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


def pose_to_feature_vector(
    coords: np.ndarray,
    normalize: bool = True,
    include_geometric: bool = True,
) -> np.ndarray:
    """Convert (25, 3) upper-body pose landmarks into a flat feature vector."""
    processed = normalize_pose_landmarks(coords) if normalize else coords.astype(np.float32)
    parts = [processed.reshape(-1)]
    if include_geometric:
        parts.append(compute_pose_geometric_features(processed))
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


def read_video_frames(video_path: str | Path, max_frames: int = 30) -> list[np.ndarray]:
    """Read up to max_frames evenly spaced RGB frames from a video file."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames: list[np.ndarray] = []
    if total > max_frames > 0:
        indices = set(np.linspace(0, total - 1, max_frames, dtype=int).tolist())
        idx = 0
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            if idx in indices:
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            idx += 1
    else:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


class LandmarkExtractor:
    """Extract and normalize Pose + Hand landmarks using MediaPipe Tasks (>= 1.0)."""

    def __init__(self, config: ExtractorConfig | None = None) -> None:
        self.config = config or ExtractorConfig()
        self._hand_landmarker = None
        self._pose_landmarker = None

    @property
    def pose_dim(self) -> int:
        if not self.config.use_pose:
            return 0
        return RAW_POSE_DIM + (POSE_GEOM_DIM if self.config.include_geometric_features else 0)

    @property
    def per_hand_dim(self) -> int:
        return RAW_HAND_DIM + (
            len(FINGERTIP_INDICES) + len(FINGER_ANGLE_TRIPLETS)
            if self.config.include_geometric_features
            else 0
        )

    @property
    def feature_dim(self) -> int:
        """Total output feature dimension per frame (Pose + max_num_hands)."""
        return self.pose_dim + self.per_hand_dim * self.config.max_num_hands

    def _get_hand_landmarker(self):
        if self._hand_landmarker is not None:
            return self._hand_landmarker

        model_path = Path(self.config.hand_model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"MediaPipe HandLandmarker model not found at '{model_path}'. "
                "Download 'hand_landmarker.task' and place it there."
            )

        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=self.config.max_num_hands,
            min_hand_detection_confidence=self.config.min_detection_confidence,
        )
        self._hand_landmarker = vision.HandLandmarker.create_from_options(options)
        return self._hand_landmarker

    def _get_pose_landmarker(self):
        if self._pose_landmarker is not None:
            return self._pose_landmarker

        model_path = Path(self.config.pose_model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"MediaPipe PoseLandmarker model not found at '{model_path}'. "
                "Download 'pose_landmarker_lite.task' and place it there."
            )

        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        options = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE,
            min_pose_detection_confidence=self.config.min_detection_confidence,
        )
        self._pose_landmarker = vision.PoseLandmarker.create_from_options(options)
        return self._pose_landmarker

    def extract_frame(self, rgb_frame: np.ndarray, return_raw: bool = False):
        """Extract normalized upper-body pose + hand features from a single RGB frame."""
        import mediapipe as mp

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_frame))
        output = np.zeros(self.feature_dim, dtype=np.float32)
        offset = 0
        raw_preview: dict[str, list] = {"pose": [], "hands": []}

        if self.config.use_pose:
            pose_res = self._get_pose_landmarker().detect(mp_image)
            if pose_res.pose_landmarks:
                lms = pose_res.pose_landmarks[0][:NUM_UPPER_POSE_LANDMARKS]
                pose_coords = np.array([[lm.x, lm.y, lm.z] for lm in lms], dtype=np.float32)
                output[0 : self.pose_dim] = pose_to_feature_vector(
                    pose_coords,
                    normalize=self.config.normalize_landmarks,
                    include_geometric=self.config.include_geometric_features,
                )
                if return_raw:
                    raw_preview["pose"] = [[round(float(lm.x), 4), round(float(lm.y), 4)] for lm in lms]
            offset = self.pose_dim

        hand_res = self._get_hand_landmarker().detect(mp_image)
        per_hand = self.per_hand_dim
        for idx, hand_lms in enumerate(hand_res.hand_landmarks[: self.config.max_num_hands]):
            coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_lms], dtype=np.float32)
            vec = landmarks_to_feature_vector(
                coords,
                normalize=self.config.normalize_landmarks,
                include_geometric=self.config.include_geometric_features,
            )
            start = offset + idx * per_hand
            output[start : start + per_hand] = vec
            if return_raw:
                raw_preview["hands"].append(
                    [[round(float(lm.x), 4), round(float(lm.y), 4)] for lm in hand_lms]
                )

        if return_raw:
            return output, raw_preview
        return output

    def extract_sequence(self, rgb_frames: list[np.ndarray], return_preview: bool = False):
        """Extract and temporally resample landmarks to (sequence_length, feature_dim)."""
        if not rgb_frames:
            empty = np.zeros((self.config.sequence_length, self.feature_dim), dtype=np.float32)
            return (empty, {"pose": [], "hands": []}, 0.0) if return_preview else empty

        vectors = []
        last_preview: dict[str, list] = {"pose": [], "hands": []}
        hand_frames = 0
        for idx, frame in enumerate(rgb_frames):
            if return_preview and idx == len(rgb_frames) - 1:
                vec, last_preview = self.extract_frame(frame, return_raw=True)
            else:
                vec = self.extract_frame(frame)
            if np.any(vec[self.pose_dim :] != 0.0):
                hand_frames += 1
            vectors.append(vec)

        resampled = resample_sequence(np.stack(vectors, axis=0), self.config.sequence_length)
        if return_preview:
            hand_ratio = round(hand_frames / len(rgb_frames), 4)
            return resampled, last_preview, hand_ratio
        return resampled

    def close(self) -> None:
        """Release MediaPipe landmarker resources."""
        if self._hand_landmarker is not None:
            self._hand_landmarker.close()
            self._hand_landmarker = None
        if self._pose_landmarker is not None:
            self._pose_landmarker.close()
            self._pose_landmarker = None
