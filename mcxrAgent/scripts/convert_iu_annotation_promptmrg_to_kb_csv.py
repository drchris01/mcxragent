#!/usr/bin/env python3
"""Convert iu_annotation_promptmrg.json to MedRAX KB import CSV format.

Input:
- iu_annotation_promptmrg.json (list of examples)
- images directory containing case subdirectories and PNG files

Output CSV columns (compatible with scripts/import_kb.py):
- report_text, image_path, diagnosis, patient_age, patient_gender, study_date, tags
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert iu_annotation_promptmrg.json to KB-ready CSV."
    )
    parser.add_argument(
        "--annotation-json",
        default="/media/desk16/zhiwei/paper_code/ahgnn_project/MedRAX/MedRAX3/data/iu_annotation_promptmrg.json",
        help="Path to iu_annotation_promptmrg.json.",
    )
    parser.add_argument(
        "--images-dir",
        default="/media/desk16/zhiwei/paper_code/ahgnn_project/MedRAX/MedRAX3/data/images",
        help="Path to images directory.",
    )
    parser.add_argument(
        "--output",
        default="/media/desk16/zhiwei/paper_code/ahgnn_project/MedRAX/MedRAX3/data/iu_annotation_promptmrg_kb.csv",
        help="Output CSV path.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of output rows. Default: no limit.",
    )
    return parser.parse_args()


def _build_rows(
    annotation_items: list[dict], images_dir: Path, limit: int | None
) -> tuple[list[dict], int]:
    rows: list[dict] = []
    missing_images = 0

    for item in annotation_items:
        report_text = str(item.get("report", "")).strip()
        split = str(item.get("split", "")).strip() or "unknown"
        image_paths = item.get("image_path", [])

        if not isinstance(image_paths, list):
            image_paths = [image_paths]

        for relative_image_path in image_paths:
            absolute_image_path = (images_dir / str(relative_image_path)).resolve()
            if not absolute_image_path.exists():
                missing_images += 1
                continue

            rows.append(
                {
                    "report_text": report_text,
                    "image_path": str(absolute_image_path),
                    "diagnosis": None,
                    "patient_age": None,
                    "patient_gender": None,
                    "study_date": None,
                    "tags": split,
                }
            )

            if limit and len(rows) >= limit:
                return rows, missing_images

    return rows, missing_images


def main() -> None:
    args = parse_args()

    annotation_json = Path(args.annotation_json).expanduser().resolve()
    images_dir = Path(args.images_dir).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()

    if not annotation_json.exists():
        raise FileNotFoundError(f"Annotation JSON not found: {annotation_json}")
    if not images_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    with annotation_json.open("r", encoding="utf-8") as f:
        annotation_items = json.load(f)

    if not isinstance(annotation_items, list):
        raise ValueError("Expected a list in iu_annotation_promptmrg.json.")

    rows, missing_images = _build_rows(annotation_items, images_dir, args.limit)

    out_df = pd.DataFrame(
        rows,
        columns=[
            "report_text",
            "image_path",
            "diagnosis",
            "patient_age",
            "patient_gender",
            "study_date",
            "tags",
        ],
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False)

    total_image_refs = sum(
        len(item.get("image_path", []))
        if isinstance(item.get("image_path", []), list)
        else 1
        for item in annotation_items
    )

    print(f"Total cases: {len(annotation_items)}")
    print(f"Total image references: {total_image_refs}")
    print(f"Missing images skipped: {missing_images}")
    print(f"Output rows: {len(out_df)}")
    print(f"Wrote: {output_path}")


if __name__ == "__main__":
    main()
