"""Prediction endpoints for uploaded video/frames or extracted landmarks."""

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from api.schemas import PredictionResponse

router = APIRouter()


@router.post("/predict", response_model=PredictionResponse)
async def predict_sign(
    model_name: str = Form("bilstm"),
    file: UploadFile = File(...),
) -> PredictionResponse:
    """Receive an input video/image and return the predicted Vietnamese sign."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    raise HTTPException(
        status_code=501,
        detail=f"Inference pipeline for model '{model_name}' is not connected yet.",
    )
