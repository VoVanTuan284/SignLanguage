"""Health check and model inventory endpoints."""

from fastapi import APIRouter
from api.schemas import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Return service status and loaded model names."""
    return HealthResponse(status="ok", available_models=[])
