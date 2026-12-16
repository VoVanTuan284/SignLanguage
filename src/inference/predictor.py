"""Unified inference pipeline for loading trained VSLR checkpoints and predicting from frames."""

import json
from pathlib import Path
import threading
import time
from typing import Any
import warnings

import joblib
import numpy as np
from sklearn.exceptions import InconsistentVersionWarning
import torch
import yaml

from src.features.extractor import ExtractorConfig, LandmarkExtractor
from src.models.sequence_rnn import SequenceRNNClassifier
from src.models.transformer import SignTransformerClassifier


def _softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


class SignLanguagePredictor:
    """Manage trained model checkpoints and run inference on RGB frame sequences."""

    def __init__(
        self,
        checkpoints_dir: str | Path = "checkpoints",
        base_config_path: str | Path = "configs/base.yaml",
        rnn_config_path: str | Path = "configs/sequence_rnn.yaml",
        transformer_config_path: str | Path = "configs/transformer_stgcn.yaml",
    ) -> None:
        self.checkpoints_dir = Path(checkpoints_dir)
        self.base_cfg = self._load_yaml(base_config_path)
        self.rnn_cfg = self._load_yaml(rnn_config_path)
        self.transformer_cfg = self._load_yaml(transformer_config_path)

        self.idx_to_label: dict[int, str] = {}
        self.num_classes: int = 0
        self.models: dict[str, Any] = {}
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._extractor_lock = threading.Lock()

        feat_cfg = self.base_cfg.get("features", {})
        self.extractor = LandmarkExtractor(
            ExtractorConfig(
                hand_model_path=feat_cfg.get("hand_model_path", "checkpoints/hand_landmarker.task"),
                pose_model_path=feat_cfg.get("pose_model_path", "checkpoints/pose_landmarker_lite.task"),
                use_pose=bool(feat_cfg.get("use_pose", True)),
                max_num_hands=int(feat_cfg.get("max_num_hands", 2)),
                min_detection_confidence=float(feat_cfg.get("min_detection_confidence", 0.5)),
                sequence_length=int(feat_cfg.get("sequence_length", 30)),
                normalize_landmarks=bool(feat_cfg.get("normalize_landmarks", True)),
                include_geometric_features=bool(feat_cfg.get("include_geometric_features", True)),
            )
        )
        self._load_artifacts()

    @staticmethod
    def _load_yaml(path: str | Path) -> dict[str, Any]:
        p = Path(path)
        if not p.exists():
            return {}
        with p.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    def _load_artifacts(self) -> None:
        label_map_path = self.checkpoints_dir / "label_map.json"
        if label_map_path.exists():
            with label_map_path.open("r", encoding="utf-8") as f:
                raw_map = json.load(f)
            self.idx_to_label = {int(v): str(k) for k, v in raw_map.items()}
            self.num_classes = max(self.idx_to_label.keys(), default=-1) + 1

        # Load lightweight classical ML models eagerly; keep random_forest lazy due to ~980MB size
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", InconsistentVersionWarning)
            for name in ("svm", "mlp"):
                pkl_path = self.checkpoints_dir / f"{name}_best.pkl"
                if pkl_path.exists():
                    self.models[name] = joblib.load(pkl_path)

        if self.num_classes > 0:
            bilstm_path = self.checkpoints_dir / "bilstm_best.pt"
            if bilstm_path.exists():
                m_cfg = self.rnn_cfg.get("model", {})
                model = SequenceRNNClassifier(
                    input_dim=self.extractor.feature_dim,
                    num_classes=self.num_classes,
                    hidden_size=int(m_cfg.get("hidden_size", 128)),
                    num_layers=int(m_cfg.get("num_layers", 2)),
                    dropout=float(m_cfg.get("dropout", 0.3)),
                    rnn_type=m_cfg.get("architecture", "bilstm"),
                ).to(self.device)
                model.load_state_dict(torch.load(bilstm_path, map_location=self.device, weights_only=True))
                model.eval()
                self.models["bilstm"] = model

            tr_path = self.checkpoints_dir / "transformer_best.pt"
            if tr_path.exists():
                m_cfg = self.transformer_cfg.get("model", {})
                model = SignTransformerClassifier(
                    input_dim=self.extractor.feature_dim,
                    num_classes=self.num_classes,
                    d_model=int(m_cfg.get("d_model", 128)),
                    nhead=int(m_cfg.get("nhead", 4)),
                    num_layers=int(m_cfg.get("num_encoder_layers", 3)),
                    dim_feedforward=int(m_cfg.get("dim_feedforward", 256)),
                    dropout=float(m_cfg.get("dropout", 0.2)),
                ).to(self.device)
                model.load_state_dict(torch.load(tr_path, map_location=self.device, weights_only=True))
                model.eval()
                self.models["transformer"] = model

    def list_available_models(self) -> list[str]:
        """Return names of models available for inference."""
        available = list(self.models.keys())
        if "random_forest" not in available and (self.checkpoints_dir / "random_forest_best.pkl").exists():
            available.append("random_forest")
        return available

    def _get_model(self, model_name: str) -> Any:
        if model_name in self.models:
            return self.models[model_name]
        if model_name == "random_forest":
            rf_path = self.checkpoints_dir / "random_forest_best.pkl"
            if rf_path.exists():
                self.models["random_forest"] = joblib.load(rf_path)
                return self.models["random_forest"]
        raise KeyError(f"Model '{model_name}' is not available. Loaded: {self.list_available_models()}")

    def predict_from_sequence(
        self, model_name: str, sequence: np.ndarray, top_k: int = 5
    ) -> dict[str, Any]:
        """Run inference on an extracted (T, D) landmark sequence."""
        model = self._get_model(model_name)
        t0 = time.perf_counter()

        pose_dim = self.extractor.pose_dim
        pose_detected = bool(pose_dim > 0 and np.any(sequence[:, :pose_dim] != 0.0))
        hands_detected = bool(np.any(sequence[:, pose_dim:] != 0.0))
        landmarks_detected = pose_detected or hands_detected
        hand_ratio = float(np.mean(np.any(sequence[:, pose_dim:] != 0.0, axis=1)))

        if model_name in ("svm", "mlp", "random_forest"):
            agg = np.concatenate([sequence.mean(axis=0), sequence.std(axis=0)], axis=0).reshape(1, -1)
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(agg)[0]
            else:
                scores = model.decision_function(agg)[0]
                probs = _softmax(np.asarray(scores, dtype=np.float64))
        else:
            tensor_in = torch.from_numpy(sequence.astype(np.float32)).unsqueeze(0).to(self.device)
            with torch.no_grad():
                logits = model(tensor_in)
                probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        top_indices = np.argsort(probs)[::-1][:top_k]
        top_items = [
            {
                "label": self.idx_to_label.get(int(idx), str(int(idx))),
                "confidence": round(float(probs[idx]), 4),
            }
            for idx in top_indices
        ]
        return {
            "model_name": model_name,
            "predicted_label": top_items[0]["label"],
            "confidence": top_items[0]["confidence"],
            "inference_time_ms": round(elapsed_ms, 3),
            "landmarks_detected": landmarks_detected,
            "hands_detected": hands_detected,
            "pose_detected": pose_detected,
            "hand_frame_ratio": round(hand_ratio, 4),
            "top_k": top_items,
        }

    def predict_from_frames(
        self, model_name: str, rgb_frames: list[np.ndarray], top_k: int = 5
    ) -> dict[str, Any]:
        """Extract Pose+Hand landmarks from RGB frames and run inference."""
        with self._extractor_lock:
            sequence, preview_landmarks, raw_hand_ratio = self.extractor.extract_sequence(
                rgb_frames, return_preview=True
            )
        result = self.predict_from_sequence(model_name, sequence, top_k=top_k)
        result["hand_frame_ratio"] = raw_hand_ratio
        result["preview_landmarks"] = preview_landmarks
        return result

    def extract_preview_landmarks(self, rgb_frame: np.ndarray) -> dict[str, list]:
        """Extract 2D pose and hand coordinates from a single frame for live skeleton overlay."""
        with self._extractor_lock:
            _, preview = self.extractor.extract_frame(rgb_frame, return_raw=True)
        return preview

    def close(self) -> None:
        self.extractor.close()
