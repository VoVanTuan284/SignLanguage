"""Base interface for all VSLR models."""

from abc import ABC, abstractmethod
from typing import Any
import numpy as np


class BaseSignModel(ABC):
    """Abstract base class to keep inference consistent across model families."""

    @abstractmethod
    def predict(self, features: np.ndarray) -> dict[str, Any]:
        """Run inference on extracted features and return label + confidence."""
        raise NotImplementedError
