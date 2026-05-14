#!/usr/bin/env python3
"""Convert MIMIC-CXR train_2000.csv to MedRAX KB import CSV format.

Input CSV defaults to the CaMCheX-prepared MIMIC-CXR subset.
Output columns are compatible with scripts/import_kb.py:
- required: report_text, image_path
- optional: diagnosis, patient_age, patient_gender, study_date, tags
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

LABEL_COLUMNS = [
    "Atelectasis",
    "Calcification of the Aorta",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Emphysema",
    "Enlarged Cardiomediastinum",
    "Fibrosis",
    "Fracture",
    "Hernia",
    "Infiltration",
    "Lung Lesion",
    "Lung Opacity",
    "Mass",
    "No Finding",
    "Nodule",
    "Pleural Effusion",
    "Pleural Other",
    "Pleural Thickening",
    "Pneumomediastinum",
    "Pneumonia",
    "Pneumoperitoneum",
    "Pneumothorax",
    "Subcutaneous Emphysema",
    "Support Devices",
    "Tortuous Aorta",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert MIMIC-CXR train_2000.csv to KB-ready CSV."
    )
    parser.add_argument(
        "--input",
        default="/media/desk16/zhiwei/paper_code/ahgnn_project/CaMCheX/CaMCheX2/data/train_2000.csv",
        help="Input CSV path. Default: CaMCheX train_2000.csv",
    )
    parser.add_argument(
        "--output",
        default="data/mimic_cxr_train_2000_kb.csv",
        help="Output CSV path. Default: data/mimic_cxr_train_2000_kb.csv",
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


def _is_positive(value: object) -> bool:
    if pd.isna(value):
        return False
    try:
        return int(value) == 1
    except Exception:
        text = str(value).strip().lower()
        return text in {"1", "true", "yes"}


def _collect_labels(row: pd.Series) -> list[str]:
    positives: list[str] = []
    for label in LABEL_COLUMNS:
        if label in row.index and _is_positive(row[label]):
            positives.append(label)

    non_no_finding = [label for label in positives if label != "No Finding"]
    if non_no_finding:
        return non_no_finding
    if "No Finding" in positives:
        return ["No Finding"]
    return []


def _build_report(report: object, labels: list[str], view_position: object, indication: object) -> str:
    report_text = "" if pd.isna(report) else str(report).strip()
    if report_text:
        return report_text

    label_text = ", ".join(labels) if labels else "No Finding"
    parts = [f"Chest X-ray findings: {label_text}."]

    if not pd.isna(view_position) and str(view_position).strip():
        parts.append(f"View position: {str(view_position).strip()}.")
    if not pd.isna(indication) and str(indication).strip():
        parts.append(f"Clinical indication: {str(indication).strip()}.")

    return " ".join(parts)


def _build_tags(labels: list[str], view_position: object) -> str:
    tags: list[str] = []
    if labels == ["No Finding"]:
        tags.append("no_finding")
    else:
        tags.extend(labels)

    if not pd.isna(view_position) and str(view_position).strip():
        tags.append(f"view:{str(view_position).strip()}")

    deduped: list[str] = []
    seen: set[str] = set()
    for tag in tags:
        normalized = str(tag).strip()
        if normalized and normalized not in seen:
            seen.add(normalized)
            deduped.append(normalized)
    return ",".join(deduped)


def main() -> None:
    args = parse_args()
    input_path = Path(args.input).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()

    if not input_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_path}")

    df = pd.read_csv(input_path)
    required_cols = {"report", "path"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required input columns: {sorted(missing)}")

    rows: list[dict[str, object]] = []
    dropped_missing_images = 0

    for _, row in df.iterrows():
        image_path = "" if pd.isna(row["path"]) else str(row["path"]).strip()
        if not image_path:
            continue

        if args.drop_missing_images and not Path(image_path).exists():
            dropped_missing_images += 1
            continue

        labels = _collect_labels(row)
        report_text = _build_report(
            row.get("report"),
            labels,
            row.get("ViewPosition"),
            row.get("clinical_indication"),
        )
        if not report_text:
            continue

        diagnosis = None
        if labels and labels != ["No Finding"]:
            diagnosis = "|".join(labels)

        rows.append(
            {
                "report_text": report_text,
                "image_path": image_path,
                "diagnosis": diagnosis,
                "patient_age": None,
                "patient_gender": None
                if pd.isna(row.get("gender"))
                else str(row.get("gender")).strip(),
                "study_date": None
                if pd.isna(row.get("StudyDateTime"))
                else str(row.get("StudyDateTime")).strip(),
                "tags": _build_tags(labels, row.get("ViewPosition")),
            }
        )

        if args.limit is not None and args.limit >= 0 and len(rows) >= args.limit:
            break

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

    print(f"Input rows: {len(df)}")
    print(f"Output rows: {len(out_df)}")
    print(f"Dropped missing images: {dropped_missing_images}")
    print(f"Wrote: {output_path}")


if __name__ == "__main__":
    main()
