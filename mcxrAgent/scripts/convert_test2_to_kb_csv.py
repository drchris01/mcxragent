#!/usr/bin/env python3
"""Convert MedRAX test CSV (e.g., data/test2.csv) to KB import CSV format.

Output columns are compatible with scripts/import_kb.py:
- required: report_text, image_path
- optional: diagnosis, patient_age, patient_gender, study_date, tags
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert test CSV to KB-ready CSV for MedRAX import."
    )
    parser.add_argument(
        "--input",
        default="data/test2.csv",
        help="Input CSV path. Default: data/test2.csv",
    )
    parser.add_argument(
        "--output",
        default="data/test2_kb.csv",
        help="Output CSV path. Default: data/test2_kb.csv",
    )
    parser.add_argument(
        "--report-col",
        default="report",
        help="Input column name for report text. Default: report",
    )
    parser.add_argument(
        "--image-col",
        default="path",
        help="Input column name for image path. Default: path",
    )
    parser.add_argument(
        "--gender-col",
        default="gender",
        help="Input column name for patient gender. Default: gender",
    )
    parser.add_argument(
        "--date-col",
        default="StudyDateTime",
        help="Input column name for study date. Default: StudyDateTime",
    )
    parser.add_argument(
        "--drop-missing-images",
        action="store_true",
        help="Drop rows where image file does not exist.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optionally keep only first N rows after cleaning.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()

    if not input_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_path}")

    df = pd.read_csv(input_path)
    required_cols = {args.report_col, args.image_col}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required input columns: {sorted(missing)}")

    out = pd.DataFrame()
    out["report_text"] = df[args.report_col].astype(str).str.strip()
    out["image_path"] = df[args.image_col].astype(str).str.strip()
    out["diagnosis"] = None
    out["patient_age"] = None
    out["patient_gender"] = df[args.gender_col] if args.gender_col in df.columns else None
    out["study_date"] = df[args.date_col] if args.date_col in df.columns else None
    out["tags"] = ""

    # Drop empty required fields.
    out = out[(out["report_text"] != "") & (out["image_path"] != "")]

    dropped_missing_images = 0
    if args.drop_missing_images:
        exists_mask = out["image_path"].map(lambda p: Path(str(p)).exists())
        dropped_missing_images = int((~exists_mask).sum())
        out = out[exists_mask]

    if args.limit is not None and args.limit >= 0:
        out = out.head(args.limit)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)

    print(f"Input rows: {len(df)}")
    print(f"Output rows: {len(out)}")
    print(f"Dropped missing images: {dropped_missing_images}")
    print(f"Wrote: {output_path}")


if __name__ == "__main__":
    main()

