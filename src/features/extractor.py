"""Landmark extraction and coordinate normalization using MediaPipe."""

from dataclasses import dataclass
import numpy as np


@dataclass
class ExtractorConfig:
    """Configuration for landmark extraction."""

    use_hands: bool = True
    use_pose: bool = True
    use_face: bool = False
    max_num_hands: int = 2
    sequence_length: int = 30
    normalize_landmarks: bool = True


class LandmarkExtractor:
    """Extract and normalize pose/hand keypoints from frames or video sequences."""

    def __init__(self, config: ExtractorConfig | None = None) -> None:
        self.config = config or ExtractorConfig()

    def extract_frame(self, frame: np.ndarray) -> np.ndarray:
        """Extract a flattened landmark vector from a single RGB/BGR frame."""
        raise NotImplementedError("Implement MediaPipe landmark extraction for a single frame.")

    def extract_sequence(self, frames: list[np.ndarray]) -> np.ndarray:
        """Extract and temporally resample landmarks to a fixed sequence length."""
        raise NotImplementedError("Implement sequence landmark extraction and resampling.")
