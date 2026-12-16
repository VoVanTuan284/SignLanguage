"""Pydantic schemas for API requests and responses."""

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    available_models: list[str] = Field(default_factory=list)


class PreviewLandmarks(BaseModel):
    pose: list[list[float]] = Field(default_factory=list)
    hands: list[list[list[float]]] = Field(default_factory=list)


class PredictionResponse(BaseModel):
    model_name: str
    predicted_label: str
    confidence: float
    inference_time_ms: float
    landmarks_detected: bool = False
    hands_detected: bool = False
    pose_detected: bool = False
    hand_frame_ratio: float = 0.0
    preview_landmarks: PreviewLandmarks | None = None
    top_k: list[dict[str, float | str]] = Field(default_factory=list)
