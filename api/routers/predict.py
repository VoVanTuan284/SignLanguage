"""Prediction endpoints for uploaded images, videos, or webcam clips."""

from pathlib import Path
import tempfile

import cv2
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
import numpy as np

from api.routers.health import get_predictor
from api.schemas import PredictionResponse, PreviewLandmarks
from src.features.extractor import read_video_frames

router = APIRouter()

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def _decode_uploaded_frames(content: bytes, filename: str, max_frames: int = 30) -> list[np.ndarray]:
    suffix = Path(filename).suffix.lower()
    if suffix in IMAGE_EXTS:
        arr = np.frombuffer(content, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(status_code=400, detail="Could not decode uploaded image.")
        return [cv2.cvtColor(img, cv2.COLOR_BGR2RGB)]

    if suffix in VIDEO_EXTS:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(content)
            tmp_path = Path(tmp.name)
        try:
            frames = read_video_frames(tmp_path, max_frames=max_frames)
        finally:
            tmp_path.unlink(missing_ok=True)

        if not frames:
            raise HTTPException(status_code=400, detail="Could not read frames from uploaded video.")
        return frames

    raise HTTPException(status_code=400, detail=f"Unsupported file extension: '{suffix}'.")


@router.post("/predict", response_model=PredictionResponse)
def predict_sign(
    request: Request,
    model_name: str = Form("transformer"),
    top_k: int = Form(5),
    file: UploadFile = File(...),
) -> PredictionResponse:
    """Receive an uploaded image/video and return top-k predicted Vietnamese signs."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    predictor = get_predictor(request)
    if model_name not in predictor.list_available_models():
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model_name}' not found. Available: {predictor.list_available_models()}",
        )

    content = file.file.read()
    frames = _decode_uploaded_frames(
        content, file.filename, max_frames=predictor.extractor.config.sequence_length
    )
    result = predictor.predict_from_frames(model_name=model_name, rgb_frames=frames, top_k=top_k)
    return PredictionResponse(**result)


@router.post("/predict_frames", response_model=PredictionResponse)
def predict_frame_batch(
    request: Request,
    model_name: str = Form("transformer"),
    top_k: int = Form(5),
    files: list[UploadFile] = File(...),
) -> PredictionResponse:
    """Receive a sliding window of image frames directly from the browser webcam."""
    if not files:
        raise HTTPException(status_code=400, detail="No frames provided.")

    predictor = get_predictor(request)
    if model_name not in predictor.list_available_models():
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model_name}' not found. Available: {predictor.list_available_models()}",
        )

    frames: list[np.ndarray] = []
    for f in files[: predictor.extractor.config.sequence_length]:
        arr = np.frombuffer(f.file.read(), dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is not None:
            frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    if not frames:
        raise HTTPException(status_code=400, detail="Could not decode any frames in batch.")

    result = predictor.predict_from_frames(model_name=model_name, rgb_frames=frames, top_k=top_k)
    return PredictionResponse(**result)


@router.post("/landmarks_preview", response_model=PreviewLandmarks)
def preview_landmarks_endpoint(
    request: Request,
    file: UploadFile = File(...),
) -> PreviewLandmarks:
    """Fast single-frame landmark extraction for continuous webcam skeleton overlay."""
    arr = np.frombuffer(file.file.read(), dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Could not decode frame.")
    predictor = get_predictor(request)
    preview = predictor.extract_preview_landmarks(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    return PreviewLandmarks(**preview)
