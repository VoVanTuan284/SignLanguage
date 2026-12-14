"""3-Fold Stratified Cross-Validation training script for VSLR models (Kaggle & Local)."""

import argparse
import json
from pathlib import Path
import sys
import time

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data.augmentation import AugmentationConfig, augment_training_fold
from src.evaluation.metrics import compute_classification_metrics
from src.models.sequence_rnn import SequenceRNNClassifier
from src.models.transformer import SignTransformerClassifier


def aggregate_sequence_features(X: np.ndarray) -> np.ndarray:
    """Aggregate (N, T, D) into (N, 2*D) using mean and std for classical ML."""
    return np.concatenate([X.mean(axis=1), X.std(axis=1)], axis=1).astype(np.float32)


def build_classical_estimator(arch_cfg: dict, seed: int):
    name = arch_cfg["name"].lower()
    if name == "svm":
        return make_pipeline(StandardScaler(), LinearSVC(C=float(arch_cfg.get("C", 1.0)), random_state=seed))
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=int(arch_cfg.get("n_estimators", 200)),
            max_depth=arch_cfg.get("max_depth"),
            n_jobs=-1,
            random_state=seed,
        )
    if name == "mlp":
        return make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=tuple(arch_cfg.get("hidden_layer_sizes", [256, 128])),
                max_iter=int(arch_cfg.get("max_iter", 300)),
                random_state=seed,
            ),
        )
    raise ValueError(f"Unsupported classical ML architecture: {name}")


def train_pytorch_fold(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    num_classes: int,
    model_cfg: dict,
    train_cfg: dict,
    device: torch.device,
) -> tuple[nn.Module, np.ndarray, float]:
    family = model_cfg["family"]
    input_dim = X_train.shape[2]

    if family == "sequence_rnn":
        model = SequenceRNNClassifier(
            input_dim=input_dim,
            num_classes=num_classes,
            hidden_size=int(model_cfg.get("hidden_size", 128)),
            num_layers=int(model_cfg.get("num_layers", 2)),
            dropout=float(model_cfg.get("dropout", 0.3)),
            rnn_type=model_cfg.get("architecture", "bilstm"),
        ).to(device)
    elif family == "transformer_stgcn":
        model = SignTransformerClassifier(
            input_dim=input_dim,
            num_classes=num_classes,
            d_model=int(model_cfg.get("d_model", 128)),
            nhead=int(model_cfg.get("nhead", 4)),
            num_layers=int(model_cfg.get("num_encoder_layers", 3)),
            dim_feedforward=int(model_cfg.get("dim_feedforward", 256)),
            dropout=float(model_cfg.get("dropout", 0.2)),
        ).to(device)
    else:
        raise ValueError(f"Unsupported deep learning family: {family}")

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=int(train_cfg.get("batch_size", 32)),
        shuffle=True,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("learning_rate", 1e-3)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )
    criterion = nn.CrossEntropyLoss()

    epochs = int(train_cfg.get("epochs", 50))
    model.train()
    for _ in range(epochs):
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()

    model.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        logits = model(torch.from_numpy(X_val).to(device))
        preds = logits.argmax(dim=1).cpu().numpy()
    latency_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(X_val), 1)
    return model, preds, latency_ms


def main() -> None:
    parser = argparse.ArgumentParser(description="Train VSLR models with 3-Fold Stratified CV.")
    parser.add_argument("--base-config", default="configs/base.yaml")
    parser.add_argument("--config", required=True, help="Model config YAML path.")
    parser.add_argument("--processed-dir", default=None, help="Override data.processed_dir.")
    args = parser.parse_args()

    with open(args.base_config, "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)
    with open(args.config, "r", encoding="utf-8") as f:
        exp_cfg = yaml.safe_load(f)

    seed = int(base_cfg["project"]["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)

    processed_dir = Path(args.processed_dir or base_cfg["data"]["processed_dir"])
    npz_path = processed_dir / "landmarks.npz"
    if not npz_path.exists():
        raise FileNotFoundError(
            f"Missing '{npz_path}'. Run 'python scripts/extract_landmarks.py' first."
        )

    data = np.load(npz_path)
    X, y = data["X"], data["y"]

    n_splits = int(base_cfg["evaluation"].get("n_splits", 3))
    unique_classes, counts = np.unique(y, return_counts=True)
    valid_classes = unique_classes[counts >= n_splits]
    if len(valid_classes) < len(unique_classes):
        dropped = len(unique_classes) - len(valid_classes)
        print(f"[WARN] Dropping {dropped} classes with fewer than {n_splits} samples for {n_splits}-Fold CV.")
        mask = np.isin(y, valid_classes)
        X, y = X[mask], y[mask]
        remap = {old: new for new, old in enumerate(sorted(valid_classes))}
        y = np.array([remap[int(lbl)] for lbl in y], dtype=np.int64)

    num_classes = int(y.max()) + 1

    aug_raw = base_cfg.get("augmentation", {})
    aug_cfg = AugmentationConfig(
        num_augmented_per_sample=int(aug_raw.get("num_augmented_per_sample", 5)),
        gaussian_jitter_std=float(aug_raw.get("gaussian_jitter_std", 0.015)),
        rotation_max_deg=float(aug_raw.get("rotation_max_deg", 15.0)),
        speed_factors=tuple(aug_raw.get("speed_factors", [0.85, 1.0, 1.15])),
        seed=seed,
    )
    include_geom = bool(base_cfg["features"].get("include_geometric_features", True))

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    checkpoints_dir = Path(base_cfg["paths"]["checkpoints_dir"])
    metrics_dir = Path(base_cfg["paths"]["reports_dir"]) / "metrics"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    model_cfg = exp_cfg["model"]
    family = model_cfg["family"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Training family='{family}' | classes={num_classes} | device='{device}' | {n_splits}-Fold CV")

    if family == "classical_ml":
        for arch_cfg in model_cfg["architectures"]:
            arch_name = arch_cfg["name"]
            fold_metrics, latencies = [], []
            best_acc, best_est = -1.0, None

            for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
                X_tr, y_tr = augment_training_fold(
                    X[train_idx], y[train_idx], config=aug_cfg, include_geometric=include_geom
                )
                X_tr_agg = aggregate_sequence_features(X_tr)
                X_va_agg = aggregate_sequence_features(X[val_idx])

                est = build_classical_estimator(arch_cfg, seed)
                est.fit(X_tr_agg, y_tr)

                t0 = time.perf_counter()
                preds = est.predict(X_va_agg)
                lat = ((time.perf_counter() - t0) * 1000.0) / max(len(val_idx), 1)
                m = compute_classification_metrics(y[val_idx], preds)
                fold_metrics.append(m)
                latencies.append(lat)
                if m["accuracy"] > best_acc:
                    best_acc, best_est = m["accuracy"], est
                print(f"  [{arch_name}] Fold {fold}: acc={m['accuracy']:.4f}, f1={m['f1_macro']:.4f}")

            joblib.dump(best_est, checkpoints_dir / f"{arch_name}_best.pkl")
            summary = {
                "model": arch_name,
                "family": family,
                "num_classes": num_classes,
                "n_splits": n_splits,
                "accuracy": float(np.mean([m["accuracy"] for m in fold_metrics])),
                "f1_macro": float(np.mean([m["f1_macro"] for m in fold_metrics])),
                "precision_macro": float(np.mean([m["precision_macro"] for m in fold_metrics])),
                "recall_macro": float(np.mean([m["recall_macro"] for m in fold_metrics])),
                "inference_latency_ms": float(np.mean(latencies)),
            }
            with (metrics_dir / f"{arch_name}.json").open("w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
    else:
        arch_name = model_cfg["architecture"]
        fold_metrics, latencies = [], []
        best_acc, best_state = -1.0, None

        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
            X_tr, y_tr = augment_training_fold(
                X[train_idx], y[train_idx], config=aug_cfg, include_geometric=include_geom
            )
            model, preds, lat = train_pytorch_fold(
                X_tr, y_tr, X[val_idx], y[val_idx], num_classes, model_cfg, exp_cfg["training"], device
            )
            m = compute_classification_metrics(y[val_idx], preds)
            fold_metrics.append(m)
            latencies.append(lat)
            if m["accuracy"] > best_acc:
                best_acc = m["accuracy"]
                best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            print(f"  [{arch_name}] Fold {fold}: acc={m['accuracy']:.4f}, f1={m['f1_macro']:.4f}")

        torch.save(best_state, checkpoints_dir / f"{arch_name}_best.pt")
        summary = {
            "model": arch_name,
            "family": family,
            "num_classes": num_classes,
            "n_splits": n_splits,
            "accuracy": float(np.mean([m["accuracy"] for m in fold_metrics])),
            "f1_macro": float(np.mean([m["f1_macro"] for m in fold_metrics])),
            "precision_macro": float(np.mean([m["precision_macro"] for m in fold_metrics])),
            "recall_macro": float(np.mean([m["recall_macro"] for m in fold_metrics])),
            "inference_latency_ms": float(np.mean(latencies)),
        }
        with (metrics_dir / f"{arch_name}.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
