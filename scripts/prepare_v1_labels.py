"""Inspect local VSL dataset and generate v1 (letters & digits) label list."""

import argparse
from pathlib import Path
import re
import numpy as np
import pandas as pd
import yaml


def is_v1_label(label: str) -> bool:
    """Return True if label represents a single Vietnamese letter or digit."""
    s = str(label).strip()
    if len(s) == 1 and s.isalpha():
        return True
    if re.fullmatch(r"\d+(\s*\(.*\))?", s):
        return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare v1 (letters & digits) label list from local data/raw.")
    parser.add_argument("--base-config", default="configs/base.yaml")
    parser.add_argument("--output", default=None, help="Output txt path (default: data/processed/v1_labels.txt).")
    args = parser.parse_args()

    with open(args.base_config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    raw_dir = Path(cfg["data"]["raw_dir"])
    processed_dir = Path(cfg["data"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.output) if args.output else (processed_dir / "v1_labels.txt")

    csv_path = raw_dir / "Dataset" / "Labels" / "label.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Missing '{csv_path}'. Download and extract the dataset into '{raw_dir}' first."
        )

    df = pd.read_csv(csv_path)
    v1_df = df[df["LABEL"].apply(is_v1_label)].copy()
    counts = v1_df["LABEL"].value_counts().sort_index()

    print(f"[INFO] Total rows in label.csv: {len(df)} | Unique labels: {df['LABEL'].nunique()}")
    print(f"[INFO] v1 (letters & digits) labels: {len(counts)} | v1 videos: {len(v1_df)}")
    print("\nTop/sample v1 counts:")
    print(counts.to_string())

    sample_npz = next((raw_dir / "Processed").rglob("*.npz"), None)
    if sample_npz is not None:
        npz_data = np.load(sample_npz, allow_pickle=True)
        print(f"\n[INFO] Sample Processed npz: {sample_npz.name} -> keys={npz_data.files}")
        for k in npz_data.files:
            arr = npz_data[k]
            print(f"  - {k}: shape={arr.shape}, dtype={arr.dtype}")

    out_path.write_text("\n".join(counts.index.tolist()), encoding="utf-8")
    print(f"\n[DONE] Saved v1 labels to '{out_path}'")


if __name__ == "__main__":
    main()
