"""API integration tests for health and prediction endpoints."""

from pathlib import Path
import tempfile

import cv2
from fastapi.testclient import TestClient
import numpy as np

from api.main import app


def test_health_endpoint() -> None:
    with TestClient(app) as client:
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        payload = response.json()
        assert payload["status"] == "ok"
        assert isinstance(payload["available_models"], list)


def test_predict_image_endpoint() -> None:
    with TestClient(app) as client:
        models = client.get("/api/v1/health").json()["available_models"]
        if not models:
            return

        model_name = "transformer" if "transformer" in models else models[0]
        blank_img = np.zeros((120, 160, 3), dtype=np.uint8)
        ok, encoded = cv2.imencode(".png", blank_img)
        assert ok

        response = client.post(
            "/api/v1/predict",
            data={"model_name": model_name, "top_k": "3"},
            files={"file": ("test.png", encoded.tobytes(), "image/png")},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["model_name"] == model_name
        assert isinstance(body["predicted_label"], str)
        assert len(body["top_k"]) == 3


def test_predict_video_endpoint() -> None:
    with TestClient(app) as client:
        models = client.get("/api/v1/health").json()["available_models"]
        if not models:
            return

        model_name = "transformer" if "transformer" in models else models[0]
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            writer = cv2.VideoWriter(
                str(tmp_path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (160, 120)
            )
            for _ in range(5):
                writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
            writer.release()

            response = client.post(
                "/api/v1/predict",
                data={"model_name": model_name, "top_k": "3"},
                files={"file": ("test.mp4", tmp_path.read_bytes(), "video/mp4")},
            )
        finally:
            tmp_path.unlink(missing_ok=True)

        assert response.status_code == 200
        body = response.json()
        assert body["model_name"] == model_name
        assert len(body["top_k"]) == 3


def test_predict_unknown_model_returns_404() -> None:
    with TestClient(app) as client:
        blank_img = np.zeros((60, 80, 3), dtype=np.uint8)
        ok, encoded = cv2.imencode(".png", blank_img)
        assert ok

        response = client.post(
            "/api/v1/predict",
            data={"model_name": "nonexistent_model", "top_k": "3"},
            files={"file": ("test.png", encoded.tobytes(), "image/png")},
        )
        assert response.status_code == 404


def test_reports_endpoint() -> None:
    with TestClient(app) as client:
        response = client.get("/api/v1/reports")
        assert response.status_code == 200
        payload = response.json()
        assert "models" in payload
        assert isinstance(payload["models"], list)


def test_predict_frames_batch_endpoint() -> None:
    with TestClient(app) as client:
        models = client.get("/api/v1/health").json()["available_models"]
        if not models:
            return

        model_name = "transformer" if "transformer" in models else models[0]
        blank_img = np.zeros((120, 160, 3), dtype=np.uint8)
        ok, encoded = cv2.imencode(".jpg", blank_img)
        assert ok
        img_bytes = encoded.tobytes()

        response = client.post(
            "/api/v1/predict_frames",
            data={"model_name": model_name, "top_k": "5"},
            files=[("files", (f"f_{i}.jpg", img_bytes, "image/jpeg")) for i in range(4)],
        )
        assert response.status_code == 200
        body = response.json()
        assert body["model_name"] == model_name
        assert "hand_frame_ratio" in body
        assert "preview_landmarks" in body
        assert len(body["top_k"]) == 5


def test_landmarks_preview_endpoint() -> None:
    with TestClient(app) as client:
        blank_img = np.zeros((120, 160, 3), dtype=np.uint8)
        ok, encoded = cv2.imencode(".jpg", blank_img)
        assert ok

        response = client.post(
            "/api/v1/landmarks_preview",
            files={"file": ("frame.jpg", encoded.tobytes(), "image/jpeg")},
        )
        assert response.status_code == 200
        body = response.json()
        assert "pose" in body and "hands" in body
