#!/usr/bin/env python3
"""Convert Chest-Bench (Eurorad) metadata to MedRAX KB import CSV format.

Input:
- eurorad_metadata.json (filtered for chest x-rays)
- images directory containing PNG/JPG files

Output CSV columns (compatible with scripts/import_kb.py):
- report_text, image_path, diagnosis, patient_age, patient_gender, study_date, tags
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List

import pandas as pd


def load_eurorad_dataset(
    dataset_path: str,
    section: str = "any",
    as_dict: bool = False,
    filter_by_caption: List[str] = [
        "xray",
        "x-ray",
        "x ray",
        "ray",
        "xr",
        "radiograph",
        "radiogram",
        "plain film",
    ],
) -> List[Dict] | Dict[str, Dict]:
    """
    Load a dataset from a JSON file.

    Args:
        dataset_path (str): Path to the JSON dataset file.
        section (str, optional): Section of the dataset to load. Defaults to "any".
        as_dict (bool, optional): Whether to return data as dict. Defaults to False.
        filter_by_caption (List[str], optional): List of strings to filter cases by caption content. Defaults to [].

    Returns:
        List[Dict] | Dict[str, Dict]: The loaded dataset as a list of dictionaries or dict if as_dict=True.

    Raises:
        FileNotFoundError: If dataset_path does not exist
        json.JSONDecodeError: If file is not valid JSON
    """

    with open(dataset_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    if filter_by_caption:
        filtered_data = {}
        for case_id, case in data.items():
            if any(
                any(x in subfig["caption"].lower() for x in filter_by_caption)
                for figure in case["figures"]
                for subfig in figure["subfigures"]
            ) or any(x in case["image_finding"].lower() for x in filter_by_caption):
                filtered_data[case_id] = case
        data = filtered_data

    if section != "any":
        section = section.strip().lower()
        if not as_dict:
            data = [
                item for item in data.values() if item.get("section", "").strip().lower() == section
            ]
        else:
            data = {
                k: v for k, v in data.items() if v.get("section", "").strip().lower() == section
            }

    elif not as_dict:
        data = list(data.values())

    return data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert Eurorad chest-bench metadata to KB-ready CSV."
    )
    parser.add_argument(
        "--dataset-json",
        default="/media/desk16/zhiwei/paper_code/ahgnn_project/MedRAX/MedRAX2/data/eurorad_metadata.json",
        help="Path to eurorad_metadata.json.",
    )
    parser.add_argument(
        "--images-dir",
        default="/media/desk16/zhiwei/paper_code/ahgnn_project/MedRAX/MedRAX2/figures",
        help="Path to images directory. Default: /media/desk16/zhiwei/paper_code/ahgnn_project/MedRAX/MedRAX2/figures",
    )
    parser.add_argument(
        "--output",
        default="data/chest_bench_kb.csv",
        help="Output CSV path.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Number of rows to keep after cleaning. Default: None (no limit)",
    )
    parser.add_argument(
        "--section",
        default="Chest imaging",
        help="Section to filter for. Default: 'Chest imaging'",
    )
    parser.add_argument(
        "--filter-xray",
        action='store_true',
        default=True,
        help="Filter for x-ray/radiograph images. Default: True",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    dataset_path = Path(args.dataset_json).expanduser().resolve()
    images_dir = Path(args.images_dir).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()

    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset JSON not found: {dataset_path}")
    if not images_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    # Prepare filter list based on argument
    filter_by_caption = [
        "xray",
        "x-ray",
        "x ray",
        "ray",
        "xr",
        "radiograph",
        "radiogram",
        "plain film",
    ] if args.filter_xray else []

    # Load dataset
    dataset = load_eurorad_dataset(
        dataset_path,
        section=args.section,
        as_dict=True,
        filter_by_caption=filter_by_caption,
    )

    # Build case_id -> first image path map
    image_map: dict[str, str] = {}
    # Iterate through subdirectories where folder name corresponds to case_id
    for subdir in images_dir.iterdir():
        if subdir.is_dir():
            case_id = subdir.name  # Folder name is the case_id
            # Look for any image files in this subdirectory
            for ext in ["*.png", "*.jpg", "*.jpeg", "*.PNG", "*.JPG", "*.JPEG"]:
                image_files = list(subdir.glob(ext))
                if image_files:
                    # Use the first image found for this case
                    image_map[case_id] = str(image_files[0].resolve())
                    break  # Only map the first image per case

    rows = []
    missing_images = 0

    for case_id, case_data in dataset.items():
        # Find corresponding image file using case_id
        image_path = image_map.get(str(case_id))
        if not image_path:
            missing_images += 1
            continue

        # Extract fields from the case data
        image_finding = case_data.get("image_finding", "")
        diagnosis = case_data.get("diagnosis", "")
        age_str = case_data.get("age", "")
        patient_gender = case_data.get("gender", "")
        section = case_data.get("section", "")

        # Process age
        age_value = None
        if age_str:
            try:
                age_value = int(age_str)
            except Exception:
                age_value = None

        # Process gender
        patient_gender_clean = None if pd.isna(patient_gender) else str(patient_gender)

        # Create tags from section
        tags = section.lower().replace(" ", "_") if section else "chest_imaging"

        rows.append(
            {
                "report_text": image_finding,
                "image_path": image_path,
                "diagnosis": diagnosis,
                "patient_age": age_value,
                "patient_gender": patient_gender_clean,
                "study_date": None,  # No specific date in the data
                "tags": tags,
            }
        )

        if args.limit and len(rows) >= args.limit:
            break

    out_df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print("the shape is ",output_path)
    out_df.to_csv(output_path, index=False)

    print(f"Dataset entries: {len(dataset)}")
    print(f"Image files indexed: {len(image_map)}")
    print(f"Missing images skipped: {missing_images}")
    print(f"Output rows: {len(out_df)}")
    print(f"Wrote: {output_path}")


if __name__ == "__main__":
    main()