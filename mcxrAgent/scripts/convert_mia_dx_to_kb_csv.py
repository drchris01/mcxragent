#!/usr/bin/env python3
"""Convert MIA-Dx.xlsx metadata to MedRAX KB import CSV format.

Input:
- MIA-Dx.xlsx (medical imaging dataset with diagnoses)
- Images directory containing corresponding image files

Output CSV columns (compatible with scripts/import_kb.py):
- report_text, image_path, diagnosis, patient_age, patient_gender, study_date, tags
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Dict, List

import pandas as pd
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert MIA-Dx.xlsx to KB-ready CSV."
    )
    parser.add_argument(
        "--input-xlsx",
        default="/media/desk16/zhiwei/paper_code/ahgnn_project/MedRAX/MedRAX3/experiments/data/MIA-Dx.xlsx",
        help="Path to MIA-Dx.xlsx file.",
    )
    parser.add_argument(
        "--images-dir",
        default="/media/desk16/zhiwei/paper_code/ahgnn_project/MedRAX/MedRAX3/experiments/data/MIA/images",
        help="Path to images directory.",
    )
    parser.add_argument(
        "--output",
        default="data/mia_dx_kb.csv",
        help="Output CSV path.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Number of rows to keep after cleaning. Default: None (no limit)",
    )
    parser.add_argument(
        "--sheet-name",
        default=0,
        help="Sheet name or index in Excel file. Default: 0 (first sheet)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    input_path = Path(args.input_xlsx).expanduser().resolve()
    images_dir = Path(args.images_dir).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()

    if not input_path.exists():
        raise FileNotFoundError(f"Input XLSX file not found: {input_path}")

    print(f"Loading MIA-Dx.xlsx from: {input_path}")

    # Load the Excel file
    df = pd.read_excel(input_path, sheet_name=args.sheet_name)

    print(f"Loaded dataset with shape: {df.shape}")
    print(f"Columns in dataset: {list(df.columns)}")

    # Build image mapping if images directory exists
    image_map: dict[str, str] = {}
    if images_dir.exists():
        print(f"Building image map from: {images_dir}")
        # Find all image files in the directory regardless of subdirectories
        for ext in ["*.png", "*.jpg", "*.jpeg", "*.PNG", "*.JPG", "*.JPEG"]:
            for img_file in images_dir.glob(ext):  # Look for images directly in the directory
                # Extract base name without extension to match with DX编号
                base_name = img_file.stem  # Name without extension
                image_map[base_name] = str(img_file.resolve())

        # Also check for subdirectories
        for ext in ["*.png", "*.jpg", "*.jpeg", "*.PNG", "*.JPG", "*.JPEG"]:
            for img_file in images_dir.rglob(ext):  # Use rglob to search recursively
                # Extract base name without extension to match with DX编号
                base_name = img_file.stem  # Name without extension
                image_map[base_name] = str(img_file.resolve())

        print(f"Indexed {len(image_map)} images")
    else:
        print(f"Images directory not found: {images_dir} - proceeding without image mapping")
        print("Creating placeholder image paths based on DX编号")

    # Process the data to fit RAG ingestion format
    rows = []
    missing_images = 0

    # Map Chinese column names to expected English fields
    col_mapping = {
        '影像描述': 'report_text',
        '诊断': 'diagnosis',
        '性别': 'patient_gender',
        '检查时间': 'study_date',
        '出生日期': 'birth_date',  # Will calculate age from this
        '影像号': 'image_id',
        'DX编号': 'dx_id'
    }

    for idx, row in df.iterrows():
        # Initialize fields
        report_text = ""
        diagnosis = ""
        patient_age = None
        patient_gender = None
        study_date = None
        tags = "mia_dx"  # Default tag

        # Map the Chinese columns to the appropriate fields
        for chinese_col, field_name in col_mapping.items():
            if chinese_col in df.columns:
                val = row[chinese_col]

                if not pd.isna(val):
                    if field_name == 'report_text':
                        report_text = str(val)
                    elif field_name == 'diagnosis':
                        diagnosis = str(val)
                    elif field_name == 'patient_gender':
                        patient_gender = str(val)
                    elif field_name == 'study_date':
                        study_date = str(val)
                    elif field_name == 'birth_date':
                        # Calculate age from birth date if both birth date and study date exist
                        if pd.notna(val) and pd.notna(row['检查时间']):
                            try:
                                birth_date = pd.to_datetime(val)
                                exam_date = pd.to_datetime(row['检查时间'])
                                patient_age = int((exam_date - birth_date).days / 365.25)
                            except:
                                patient_age = None

        # Try to find image path based on DX编号
        image_path = None

        # Get the DX编号 from the row to match with image filename
        dx_id = str(int(row['DX编号'])) if not pd.isna(row['DX编号']) else None
        if dx_id and dx_id in image_map:
            image_path = image_map[dx_id]

        # If image_path is still None, create a placeholder
        if image_path is None:
            if dx_id:
                image_path = f"placeholder_{dx_id}.jpg"  # Use a placeholder with the DX编号
            else:
                image_path = f"placeholder_{idx}.jpg"  # Fallback with row index

        if image_path is None and len(image_map) > 0:
            missing_images += 1

        # Only add the row if we have report_text (which is required)
        if report_text and report_text.strip():  # Only add if report_text is not empty
            rows.append({
                "report_text": report_text,
                "image_path": image_path,
                "diagnosis": diagnosis if pd.notna(diagnosis) else "",
                "patient_age": patient_age,
                "patient_gender": patient_gender,
                "study_date": study_date,
                "tags": tags,
            })

        if args.limit and len(rows) >= args.limit:
            break

    out_df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("the shape is ", output_path)
    out_df.to_csv(output_path, index=False)

    print(f"Input rows: {len(df)}")
    print(f"Image files indexed: {len(image_map)}")
    print(f"Missing images skipped: {missing_images}")
    print(f"Output rows: {len(out_df)}")
    print(f"Wrote: {output_path}")

    # Print sample of output to verify
    if len(out_df) > 0:
        print("\nSample output (first 3 rows):")
        print(out_df.head(3))


if __name__ == "__main__":
    main()