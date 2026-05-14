#!/usr/bin/env python3
"""Convert annotation.json to MedRAX KB import CSV format.

Input:
- annotation.json with train/val/test splits
- images directory containing case subdirectories and PNG files

Output CSV columns (compatible with KB import):
- report_text, image_path, diagnosis, patient_age, patient_gender, study_date, tags
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert annotation.json to KB-ready CSV."
    )
    parser.add_argument(
        "--annotation-json",
        default="/media/desk16/zhiwei/paper_code/ahgnn_project/MedRAX/MedRAX3/data/annotation.json",
        help="Path to annotation.json.",
    )
    parser.add_argument(
        "--images-dir",
        default="/media/desk16/zhiwei/paper_code/ahgnn_project/MedRAX/MedRAX3/data/images",
        help="Path to images directory.",
    )
    parser.add_argument(
        "--output",
        default="/media/desk16/zhiwei/paper_code/ahgnn_project/MedRAX/MedRAX3/data/annotation_kb.csv",
        help="Output CSV path.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of output rows. Default: no limit.",
    )
    return parser.parse_args()


def _build_rows(annotation_data: dict, images_dir: Path, limit: int | None) -> tuple[list[dict], int]:
    rows: list[dict] = []
    missing_images = 0

    for split, items in annotation_data.items():
        for item in items:
            report_text = str(item.get("report", "")).strip()
            image_paths = item.get("image_path", [])

            for relative_image_path in image_paths:
                absolute_image_path = (images_dir / relative_image_path).resolve()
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
        annotation_data = json.load(f)

    rows, missing_images = _build_rows(annotation_data, images_dir, args.limit)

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

    total_cases = sum(len(items) for items in annotation_data.values())
    total_image_refs = sum(
        len(item.get("image_path", []))
        for items in annotation_data.values()
        for item in items
    )

    print(f"Split groups: {list(annotation_data.keys())}")
    print(f"Total cases: {total_cases}")
    print(f"Total image references: {total_image_refs}")
    print(f"Missing images skipped: {missing_images}")
    print(f"Output rows: {len(out_df)}")
    print(f"Wrote: {output_path}")


if __name__ == "__main__":
    main()
