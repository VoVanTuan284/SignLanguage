"""Health check and model inventory endpoints."""

from fastapi import APIRouter, Request
from api.schemas import HealthResponse
from src.inference.predictor import SignLanguagePredictor

router = APIRouter()


def get_predictor(request: Request) -> SignLanguagePredictor:
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        predictor = SignLanguagePredictor()
        request.app.state.predictor = predictor
    return predictor


@router.get("/health", response_model=HealthResponse)
def health_check(request: Request) -> HealthResponse:
    """Return service status and loaded model names."""
    predictor = get_predictor(request)
    return HealthResponse(status="ok", available_models=predictor.list_available_models())
