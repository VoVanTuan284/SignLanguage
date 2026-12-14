"""Classical ML model wrappers (SVM, Random Forest, MLP)."""

from typing import Any
import numpy as np
from src.models.base import BaseSignModel


class ClassicalMLModel(BaseSignModel):
    """Wrapper for scikit-learn classifiers trained on aggregated landmark features."""

    def __init__(self, model: Any, class_names: list[str]) -> None:
        self.model = model
        self.class_names = class_names

    def predict(self, features: np.ndarray) -> dict[str, Any]:
        """Predict sign class and probability distribution."""
        raise NotImplementedError("Implement classical ML inference.")
