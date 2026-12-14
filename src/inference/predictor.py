"""Predictor class used by FastAPI to serve multiple trained model architectures."""

from pathlib import Path
from typing import Any


class SignLanguagePredictor:
    """Manage loaded model checkpoints and run inference on incoming inputs."""

    def __init__(self, checkpoints_dir: str | Path = "checkpoints") -> None:
        self.checkpoints_dir = Path(checkpoints_dir)
        self.models: dict[str, Any] = {}

    def list_available_models(self) -> list[str]:
        """Return names of models currently available for inference."""
        return list(self.models.keys())

    def predict(self, model_name: str, payload: Any) -> dict[str, Any]:
        """Run inference using the selected model architecture."""
        raise NotImplementedError("Implement checkpoint loading and model inference.")
