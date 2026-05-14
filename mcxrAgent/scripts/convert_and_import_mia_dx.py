#!/usr/bin/env python3
"""Complete script to convert MIA-Dx.xlsx to RAG-ready format and import to KB.

This script combines the conversion from MIA-Dx.xlsx to CSV format and then imports
the data into the MedRAX RAG knowledge base.

Steps:
1. Convert MIA-Dx.xlsx to the appropriate CSV format with required columns
2. Import the CSV into the RAG knowledge base
"""

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert MIA-Dx.xlsx and import to RAG knowledge base."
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
        "--temp-csv",
        default="data/mia_dx_kb.csv",
        help="Temporary CSV output path.",
    )
    parser.add_argument(
        "--index-path",
        default="data/rag/faiss_index",
        help="Path for FAISS vector index.",
    )
    parser.add_argument(
        "--metadata-path",
        default="data/rag/metadata.json",
        help="Path for metadata JSON file.",
    )
    parser.add_argument(
        "--images-path",
        default="data/rag/images",
        help="Path for images in RAG system.",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="Device for embeddings (cuda/cpu).",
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
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Ensure output directory exists
    temp_csv_path = Path(args.temp_csv)
    temp_csv_path.parent.mkdir(parents=True, exist_ok=True)

    print("Step 1: Converting MIA-Dx.xlsx to CSV format...")

    # Construct the conversion command
    convert_cmd = [
        sys.executable,
        "/media/desk16/zhiwei/paper_code/ahgnn_project/MedRAX/MedRAX3/scripts/convert_mia_dx_to_kb_csv.py",
        "--input-xlsx", args.input_xlsx,
        "--images-dir", args.images_dir,
        "--output", str(temp_csv_path)
    ]

    try:
        result = subprocess.run(convert_cmd, capture_output=True, text=True, check=True)
        print(result.stdout)
        if result.stderr:
            print("STDERR:", result.stderr)
        print("Conversion completed successfully!")
    except subprocess.CalledProcessError as e:
        print(f"Error during conversion: {e}")
        print(f"STDOUT: {e.stdout}")
        print(f"STDERR: {e.stderr}")
        return 1

    print("\nStep 2: Importing CSV to RAG knowledge base...")

    # Construct the import command
    import_cmd = [
        sys.executable,
        "/media/desk16/zhiwei/paper_code/ahgnn_project/MedRAX/MedRAX3/scripts/import_kb.py",
        "--input", str(temp_csv_path),
        "--index-path", args.index_path,
        "--metadata-path", args.metadata_path,
        "--images-path", args.images_path,
        "--device", args.device,
        "--batch-size", str(args.batch_size)
    ]

    # Add images root if specified
    if args.images_dir:
        import_cmd.extend(["--images-root", args.images_dir])

    # Add skip-missing-images flag if specified
    if args.skip_missing_images:
        import_cmd.append("--skip-missing-images")

    try:
        # Run the import command and stream output in real-time
        print("Starting import process...")
        result = subprocess.run(import_cmd, check=True)
        print("Import completed successfully!")
    except subprocess.CalledProcessError as e:
        print(f"Error during import: {e}")
        return 1

    print(f"\nSuccessfully converted and imported MIA-Dx.xlsx to RAG knowledge base!")
    print(f"CSV saved to: {temp_csv_path}")
    print(f"Index saved to: {args.index_path}")
    print(f"Metadata saved to: {args.metadata_path}")

    return 0


if __name__ == "__main__":
    exit(main())