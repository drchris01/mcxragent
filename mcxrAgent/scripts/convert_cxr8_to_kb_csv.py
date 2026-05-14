#!/usr/bin/env python3
"""Convert NIH CXR8 metadata to MedRAX KB import CSV format.

Input:
- Data_Entry_2017_v2020.csv (or compatible)
- images directory containing PNG files

Output CSV columns (compatible with scripts/import_kb.py):
- report_text, image_path, diagnosis, patient_age, patient_gender, study_date, tags
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert CXR8 metadata to KB-ready CSV."
    )
    parser.add_argument(
        "--dataset-root",
        default="/media/desk16/zhiwei/data/CXR8/CXR8",
        help="CXR8 dataset root path.",
    )
    parser.add_argument(
        "--metadata-csv",
        default=None,
        help="Path to Data_Entry csv. Default: <dataset-root>/Data_Entry_2017_v2020.csv",
    )
    parser.add_argument(
        "--images-dir",
        default=None,
        help="Path to images directory. Default: <dataset-root>/images",
    )
    parser.add_argument(
        "--output",
        default="data/cxr8_test1000_kb.csv",
        help="Output CSV path.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=1000,
        help="Number of rows to keep after cleaning. Default: 1000",
    )
    parser.add_argument(
        "--sample-mode",
        choices=["first", "random"],
        default="random",
        help="How to choose rows before limit.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used when sample-mode=random.",
    )
    return parser.parse_args()


def _label_to_tags(label_text: str) -> str:
    labels = [x.strip() for x in str(label_text).split("|") if x.strip()]
    if labels == ["No Finding"]:
        return "no_finding"
    return ",".join(labels)


def _build_report(label_text: str, view_position: str | None) -> str:
    label_text = str(label_text).strip()
    if not label_text:
        label_text = "No Finding"
    vp = (view_position or "").strip()
    if vp:
        return f"Chest X-ray findings: {label_text}. View position: {vp}."
    return f"Chest X-ray findings: {label_text}."


def main() -> None:
    args = parse_args()

    dataset_root = Path(args.dataset_root).expanduser().resolve()
    metadata_csv = (
        Path(args.metadata_csv).expanduser().resolve()
        if args.metadata_csv
        else dataset_root / "Data_Entry_2017_v2020.csv"
    )
    images_dir = (
        Path(args.images_dir).expanduser().resolve()
        if args.images_dir
        else dataset_root / "images"
    )
    output_path = Path(args.output).expanduser().resolve()

    if not metadata_csv.exists():
        raise FileNotFoundError(f"Metadata CSV not found: {metadata_csv}")
    if not images_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    df = pd.read_csv(metadata_csv)
    needed = {"Image Index", "Finding Labels"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Metadata CSV missing columns: {sorted(missing)}")

    # Build image filename -> absolute path map once for reliable path resolution.
    image_map: dict[str, str] = {}
    for p in images_dir.rglob("*.png"):
        image_map[p.name] = str(p.resolve())

    if args.sample_mode == "random":
        df = df.sample(frac=1, random_state=args.seed).reset_index(drop=True)

    rows = []
    missing_images = 0

    for _, row in df.iterrows():
        image_name = str(row["Image Index"]).strip()
        image_path = image_map.get(image_name)
        if not image_path:
            missing_images += 1
            continue

        labels = str(row.get("Finding Labels", "")).strip()
        patient_age = row.get("Patient Age", None)
        patient_gender = row.get("Patient Sex", None)
        view_position = None if pd.isna(row.get("View Position", None)) else str(row.get("View Position"))

        age_value = None
        if patient_age is not None and not pd.isna(patient_age):
            try:
                age_value = int(patient_age)
            except Exception:
                age_value = None

        report_text = _build_report(labels, view_position)
        diagnosis = None if labels == "No Finding" else labels
        tags = _label_to_tags(labels)

        rows.append(
            {
                "report_text": report_text,
                "image_path": image_path,
                "diagnosis": diagnosis,
                "patient_age": age_value,
                "patient_gender": None if pd.isna(patient_gender) else str(patient_gender),
                "study_date": None,
                "tags": tags,
            }
        )

        if args.limit and len(rows) >= args.limit:
            break

    out_df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False)

    print(f"Metadata rows: {len(df)}")
    print(f"Image files indexed: {len(image_map)}")
    print(f"Missing images skipped: {missing_images}")
    print(f"Output rows: {len(out_df)}")
    print(f"Wrote: {output_path}")


if __name__ == "__main__":
    main()

