"""Extract MediaPipe HandLandmarker features from raw video/image dataset in parallel."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import urllib.request

os.environ.setdefault("GLOG_minloglevel", "2")

import cv2
import numpy as np
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.features.extractor import ExtractorConfig, LandmarkExtractor

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)

_WORKER_EXTRACTOR: LandmarkExtractor | None = None


def _init_worker(cfg_dict: dict) -> None:
    global _WORKER_EXTRACTOR
    _WORKER_EXTRACTOR = LandmarkExtractor(ExtractorConfig(**cfg_dict))


def _read_media_frames(path: Path, target_frames: int = 30) -> list[np.ndarray]:
    if path.suffix.lower() in IMAGE_EXTS:
        img = cv2.imread(str(path))
        return [cv2.cvtColor(img, cv2.COLOR_BGR2RGB)] if img is not None else []

    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    if total > target_frames > 0:
        indices = set(np.linspace(0, total - 1, target_frames, dtype=int).tolist())
        idx = 0
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            if idx in indices:
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            idx += 1
    else:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def _process_one_file(item: tuple[str, int]) -> tuple[np.ndarray, int] | None:
    file_path, label_idx = item
    assert _WORKER_EXTRACTOR is not None
    frames = _read_media_frames(Path(file_path), target_frames=_WORKER_EXTRACTOR.config.sequence_length)
    if not frames:
        return None
    seq = _WORKER_EXTRACTOR.extract_sequence(frames)
    return seq, label_idx


def ensure_task_model(model_path: Path, url: str) -> None:
    if model_path.exists():
        return
    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Downloading {model_path.name} to {model_path}...")
    urllib.request.urlretrieve(url, model_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract MediaPipe landmarks from dataset directory.")
    parser.add_argument("--base-config", default="configs/base.yaml")
    parser.add_argument("--raw-dir", default=None, help="Override data.raw_dir from base config.")
    parser.add_argument("--processed-dir", default=None, help="Override data.processed_dir from base config.")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument(
        "--labels-file",
        default=None,
        help="Optional text file (one label per line) to extract only a subset of classes (e.g. v1 letters/digits).",
    )
    parser.add_argument(
        "--csv-path",
        default=None,
        help="Optional path to label.csv (columns VIDEO, LABEL). Auto-detected if Dataset/Labels/label.csv exists.",
    )
    args = parser.parse_args()

    with open(args.base_config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    raw_dir = Path(args.raw_dir or cfg["data"]["raw_dir"])
    processed_dir = Path(args.processed_dir or cfg["data"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    feat_cfg = cfg["features"]
    ensure_task_model(Path(feat_cfg["hand_model_path"]), HAND_MODEL_URL)
    if feat_cfg.get("use_pose", True) and "pose_model_path" in feat_cfg:
        ensure_task_model(Path(feat_cfg["pose_model_path"]), POSE_MODEL_URL)

    allowed: set[str] | None = None
    if args.labels_file:
        allowed = {
            line.strip()
            for line in Path(args.labels_file).read_text(encoding="utf-8").splitlines()
            if line.strip()
        }

    auto_csv = raw_dir / "Dataset" / "Labels" / "label.csv"
    csv_path = Path(args.csv_path) if args.csv_path else (auto_csv if auto_csv.exists() else None)

    if csv_path and csv_path.exists():
        import pandas as pd

        df = pd.read_csv(csv_path)
        if allowed is not None:
            df = df[df["LABEL"].astype(str).isin(allowed)]
        search_root = (raw_dir / "Dataset") if (raw_dir / "Dataset").exists() else raw_dir
        video_lookup = {
            p.name: p
            for p in search_root.rglob("*")
            if p.is_file() and p.suffix.lower() in (VIDEO_EXTS | IMAGE_EXTS)
        }
        unique_labels = sorted(df["LABEL"].astype(str).unique())
        label_map = {lbl: idx for idx, lbl in enumerate(unique_labels)}
        tasks = []
        for row in df.itertuples():
            vpath = video_lookup.get(str(row.VIDEO))
            if vpath is not None:
                tasks.append((str(vpath), label_map[str(row.LABEL)]))
    else:
        class_dirs = sorted(p for p in raw_dir.iterdir() if p.is_dir())
        if allowed is not None:
            class_dirs = [d for d in class_dirs if d.name in allowed]
        if not class_dirs:
            raise FileNotFoundError(
                f"No class subdirectories or label.csv found in '{raw_dir}'. "
                "Check dataset path or --labels-file."
            )
        label_map = {d.name: idx for idx, d in enumerate(class_dirs)}
        tasks = []
        for d in class_dirs:
            idx = label_map[d.name]
            for fpath in sorted(d.rglob("*")):
                if fpath.is_file() and fpath.suffix.lower() in (VIDEO_EXTS | IMAGE_EXTS):
                    tasks.append((str(fpath), idx))

    if not tasks:
        raise RuntimeError(f"No video or image files found inside '{raw_dir}'.")

    num_workers = args.workers or int(cfg["data"].get("num_workers", 4))
    print(f"[INFO] Extracting {len(tasks)} files across {len(label_map)} classes ({num_workers} workers)...")

    X_list, y_list = [], []
    with ProcessPoolExecutor(
        max_workers=num_workers,
        initializer=_init_worker,
        initargs=(feat_cfg,),
    ) as pool:
        for idx, res in enumerate(pool.map(_process_one_file, tasks, chunksize=8), start=1):
            if res is not None:
                seq, lbl = res
                X_list.append(seq)
                y_list.append(lbl)
            if idx % 200 == 0 or idx == len(tasks):
                print(f"[PROGRESS] {idx} / {len(tasks)} files processed...", flush=True)

    X = np.stack(X_list, axis=0).astype(np.float32)
    y = np.array(y_list, dtype=np.int64)

    np.savez_compressed(processed_dir / "landmarks.npz", X=X, y=y)
    with (processed_dir / "label_map.json").open("w", encoding="utf-8") as f:
        json.dump(label_map, f, ensure_ascii=False, indent=2)

    print(f"[DONE] Saved X={X.shape}, y={y.shape} to '{processed_dir / 'landmarks.npz'}'")


if __name__ == "__main__":
    main()
