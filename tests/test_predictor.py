"""Integration tests for SignLanguagePredictor with trained checkpoints."""

import numpy as np
import pytest
from src.inference.predictor import SignLanguagePredictor


def test_predictor_loads_models_and_predicts() -> None:
    predictor = SignLanguagePredictor()
    try:
        available = predictor.list_available_models()
        if not available:
            pytest.skip("No trained checkpoints found in checkpoints/.")

        seq = np.zeros((30, predictor.extractor.feature_dim), dtype=np.float32)
        for model_name in ("svm", "mlp", "bilstm", "transformer"):
            if model_name not in available:
                continue
            res = predictor.predict_from_sequence(model_name, seq, top_k=3)
            assert res["model_name"] == model_name
            assert isinstance(res["predicted_label"], str)
            assert 0.0 <= res["confidence"] <= 1.0
            assert len(res["top_k"]) == 3
    finally:
        predictor.close()
