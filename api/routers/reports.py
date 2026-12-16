"""Endpoints exposing evaluation benchmark reports and EDA summary."""

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter

router = APIRouter()

CKPT_MAP = {
    "svm": "svm_best.pkl",
    "mlp": "mlp_best.pkl",
    "random_forest": "random_forest_best.pkl",
    "bilstm": "bilstm_best.pt",
    "transformer": "transformer_best.pt",
}


@router.get("/reports")
def get_reports() -> dict[str, Any]:
    """Return model benchmark metrics, checkpoint sizes, and EDA summary."""
    metrics_dir = Path("reports/metrics")
    ckpt_dir = Path("checkpoints")
    eda_summary: dict[str, Any] = {}
    models: list[dict[str, Any]] = []

    if metrics_dir.exists():
        eda_path = metrics_dir / "eda_summary.json"
        if eda_path.exists():
            eda_summary = json.loads(eda_path.read_text(encoding="utf-8"))

        for path in sorted(metrics_dir.glob("*.json")):
            if path.name == "eda_summary.json" or path.name.endswith(("_history.json", "_errors.json")):
                continue
            item = json.loads(path.read_text(encoding="utf-8"))
            ckpt_file = ckpt_dir / CKPT_MAP.get(item.get("model", ""), "")
            item["checkpoint_mb"] = (
                round(ckpt_file.stat().st_size / (1024 * 1024), 2) if ckpt_file.exists() else None
            )
            models.append(item)

    models.sort(key=lambda m: m.get("f1_macro", 0.0), reverse=True)
    return {"eda_summary": eda_summary, "models": models}
