#!/usr/bin/env python3
"""Bulk import cases into MedRAX RAG knowledge base.

Supported input formats:
1) CSV rows with columns:
   - required: report_text, image_path
   - optional: diagnosis, patient_age, patient_gender, study_date, tags
2) JSON exported by the RAG UI (contains a top-level "cases" list)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from medrax.rag import RAGConfig, RAGRetriever


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Import cases into MedRAX RAG knowledge base from CSV or JSON."
    )
    parser.add_argument("--input", required=True, help="Path to input file (.csv or .json)")
    parser.add_argument(
        "--format",
        choices=["auto", "csv", "json"],
        default="auto",
        help="Input format. Default: auto (infer from extension).",
    )
    parser.add_argument(
        "--images-root",
        default=None,
        help="Base directory for relative image_path values in input rows.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for embedding/indexing. Default: 32.",
    )
    parser.add_argument(
        "--skip-missing-images",
        action="store_true",
        help="Skip rows with missing image files instead of failing.",
    )
    parser.add_argument("--index-path", default="data/rag_iu/faiss_index")
    parser.add_argument("--metadata-path", default="data/rag_iu/metadata.json")
    parser.add_argument("--images-path", default="data/rag_iu/images")
    parser.add_argument("--device", default="cuda", help="Embedding device: cuda/cpu.")
    return parser.parse_args()


def infer_format(path: Path, fmt: str) -> str:
    if fmt != "auto":
        return fmt
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return "csv"
    if suffix == ".json":
        return "json"
    raise ValueError(f"Cannot infer format from extension: {path.suffix}")


def _is_nan_like(value: Any) -> bool:
    return pd.isna(value) or (isinstance(value, str) and value.strip() == "")


def parse_tags(value: Any) -> List[str]:
    if value is None or _is_nan_like(value):
        return []
    if isinstance(value, list):
        return [str(t).strip() for t in value if str(t).strip()]
    return [t.strip() for t in str(value).split(",") if t.strip()]


def resolve_image_path(raw_path: str, images_root: Path | None, input_parent: Path) -> Path:
    p = Path(raw_path)
    return p
    # if p.is_absolute():
    #     return p
    # if images_root is not None:
    #     return images_root / p
    # return input_parent / p


def load_from_csv(input_path: Path, images_root: Path | None) -> Tuple[List[str], List[str], List[Dict[str, Any]]]:
    df = pd.read_csv(input_path)
    required = {"report_text", "image_path"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing required columns: {sorted(missing)}")

    reports: List[str] = []
    image_paths: List[str] = []
    metadata_list: List[Dict[str, Any]] = []

    for _, row in df.iterrows():
        report_text = str(row["report_text"]).strip()
        image_path = str(row["image_path"]).strip()
        if not report_text or not image_path:
            continue

        resolved = resolve_image_path(image_path, images_root, input_path.parent)
        reports.append(report_text)
        image_paths.append(str(resolved))

        patient_age = row.get("patient_age", None)
        age = None if _is_nan_like(patient_age) else int(patient_age)

        metadata_list.append(
            {
                "diagnosis": None if _is_nan_like(row.get("diagnosis", None)) else str(row["diagnosis"]).strip(),
                "patient_age": age,
                "patient_gender": None
                if _is_nan_like(row.get("patient_gender", None))
                else str(row["patient_gender"]).strip(),
                "study_date": None
                if _is_nan_like(row.get("study_date", None))
                else str(row["study_date"]).strip(),
                "tags": parse_tags(row.get("tags", None)),
            }
        )

    return reports, image_paths, metadata_list


def load_from_json(
    input_path: Path, images_root: Path | None
) -> Tuple[List[str], List[str], List[Dict[str, Any]]]:
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if "cases" in data and isinstance(data["cases"], list):
        cases = data["cases"]
    else:
        raise ValueError("JSON format not supported. Expected top-level 'cases' list.")

    reports: List[str] = []
    image_paths: List[str] = []
    metadata_list: List[Dict[str, Any]] = []

    for case in cases:
        report_text = str(case.get("report_text", "")).strip()
        image_path = str(case.get("image_path", "")).strip()
        if not report_text or not image_path:
            continue

        resolved = resolve_image_path(image_path, images_root, input_path.parent)
        reports.append(report_text)
        image_paths.append(str(resolved))
        metadata_list.append(
            {
                "diagnosis": case.get("diagnosis"),
                "findings": case.get("findings"),
                "patient_age": case.get("patient_age"),
                "patient_gender": case.get("patient_gender"),
                "study_date": case.get("study_date"),
                "tags": parse_tags(case.get("tags", [])),
            }
        )

    return reports, image_paths, metadata_list


def filter_missing_images(
    reports: List[str],
    image_paths: List[str],
    metadata_list: List[Dict[str, Any]],
    skip_missing_images: bool,
) -> Tuple[List[str], List[str], List[Dict[str, Any]], int]:
    kept_reports: List[str] = []
    kept_images: List[str] = []
    kept_meta: List[Dict[str, Any]] = []
    missing_count = 0

    for report, img, meta in zip(reports, image_paths, metadata_list):
        if Path(img).exists():
            kept_reports.append(report)
            kept_images.append(img)
            kept_meta.append(meta)
        else:
            missing_count += 1
            if not skip_missing_images:
                raise FileNotFoundError(
                    f"Image file not found: {img}. Use --skip-missing-images to ignore."
                )

    return kept_reports, kept_images, kept_meta, missing_count


def main() -> None:
    args = parse_args()
    input_path = Path(args.input).expanduser().resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    fmt = infer_format(input_path, args.format)
    images_root = Path(args.images_root).expanduser().resolve() if args.images_root else None

    if fmt == "csv":
        reports, image_paths, metadata_list = load_from_csv(input_path, images_root)
    else:
        reports, image_paths, metadata_list = load_from_json(input_path, images_root)

    reports, image_paths, metadata_list, missing_count = filter_missing_images(
        reports, image_paths, metadata_list, args.skip_missing_images
    )

    if not reports:
        print("No valid cases to import.")
        return

    config = RAGConfig(
        index_path=args.index_path,
        metadata_path=args.metadata_path,
        images_path=args.images_path,
        device=args.device,
    )
    retriever = RAGRetriever(config)
    retriever.load()

    total = len(reports)
    batch_size = max(1, int(args.batch_size))
    imported = 0
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        batch_reports = reports[start:end]
        batch_images = image_paths[start:end]
        batch_meta = metadata_list[start:end]
        retriever.index_batch(batch_reports, batch_images, batch_meta)
        imported += len(batch_reports)
        print(f"Imported {imported}/{total}")

    retriever.save()
    stats = retriever.get_stats()

    print("Import completed.")
    print(f"Imported cases: {imported}")
    print(f"Skipped missing images: {missing_count}")
    print(f"Total cases in KB: {stats.get('total_cases')}")
    print(f"Vector index size: {stats.get('vector_index_size')}")


if __name__ == "__main__":
    main()


# import pandas as pd
# import os
# import torch
# import yaml
# from lightning.pytorch import Trainer
# import numpy as np
# os.chdir("/media/desk16/zhiwei/paper_code/ahgnn_project/CaMCheX/CaMCheX")

# test_data = pd.read_csv("data/test.csv")
# test_data.iloc[:1000,:].to_csv("/media/desk16/zhiwei/paper_code/ahgnn_project/MedRAX/MedRAX2/data/test2.csv",index=False)

# python import_kb.py \
#     --input ../data/iu_annotation_promptmrg_kb.csv \
#     --format csv \
#     --batch-size 32 \
#     --device cuda