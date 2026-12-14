"""HTTP client for communicating with the FastAPI backend."""

import os
from typing import Any
import requests

API_BASE_URL = os.getenv("VSLR_API_URL", "http://127.0.0.1:8000/api/v1")


def check_api_health(timeout: float = 1.5) -> dict[str, Any]:
    """Check whether the FastAPI backend is reachable."""
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=timeout)
        response.raise_for_status()
        return response.json()
    except requests.RequestException:
        return {"status": "offline", "available_models": []}
