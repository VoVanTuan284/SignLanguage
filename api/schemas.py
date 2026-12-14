"""Pydantic schemas for API requests and responses."""

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    available_models: list[str] = Field(default_factory=list)


class PredictionResponse(BaseModel):
    model_name: str
    predicted_label: str
    confidence: float
    inference_time_ms: float
    top_k: list[dict[str, float | str]] = Field(default_factory=list)
