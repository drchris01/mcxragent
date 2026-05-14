#!/usr/bin/env python3
"""Minimal RAG-style report generation benchmark.

Flow:
1) Input one image path (or select N images from CSV)
2) Retrieve similar cases by image with RAG
3) Generate report in style of retrieved reports
4) Save ground-truth and generated report side-by-side
"""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from openai import OpenAI

from evalcap.bleu.bleu import Bleu
from evalcap.cider.cider import Cider
from evalcap.rouge.rouge import Rouge
from evalcap.tokenizer.ptbtokenizer import PTBTokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = PROJECT_ROOT / "data" / "iu_annotation_promptmrg_kb.csv"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "results"
SUMMARY_SUFFIX = "_scores.json"


def ensure_project_import_path() -> None:
    import sys

    root_str = str(PROJECT_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


def to_data_url(image_path: str) -> str:
    mime_type, _ = mimetypes.guess_type(image_path)
    if not mime_type:
        mime_type = "image/png"

    with open(image_path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def retrieve_similar_cases(image_path: str, top_k: int) -> Dict[str, Any]:
    # Delayed import to avoid import issues before sys.path setup.
    from mcxragent.tools.rag_retrieval import RAGRetrievalTool

    rag_tool = RAGRetrievalTool()
    result, metadata = rag_tool._run(image_path=image_path, top_k=top_k)
    return {"result": result, "metadata": metadata}


def build_style_prompt(similar_cases: List[Dict[str, Any]]) -> str:
    if not similar_cases:
        return (
            "No similar report found. "
            "Write one concise chest X-ray report paragraph in dataset style. "
            "Prefer short factual sentences and standard radiology phrasing."
        )

    primary_case = similar_cases[0]
    primary_report = (primary_case.get("report_excerpt") or "").strip()
    lines = [
        "Write the final report in the style of the retrieved dataset reports.",
        "Use the first retrieved report as the primary template and keep its sentence pattern whenever the image supports it.",
        "Only change statements that are not supported by the current image.",
        "Prefer common dataset wording such as 'No focal airspace opacity', 'No pleural effusion', 'No pneumothorax', 'Cardiomediastinal silhouette is within normal limits' when appropriate.",
        "Do not invent abnormalities. Do not explain your reasoning. Output only one plain report paragraph.",
        "",
        "Primary template report:",
        primary_report,
        "",
        "Additional retrieved reports for wording reference:",
        "",
    ]

    for i, c in enumerate(similar_cases[1:], start=2):
        case_id = c.get("case_id", "unknown")
        sim = c.get("similarity_score", "na")
        report = (c.get("report_excerpt") or "").strip()
        lines.append(f"Reference {i} | case_id={case_id} | similarity={sim}")
        lines.append(report)
        lines.append("")

    return "\n".join(lines)


def generate_report(
    client: OpenAI,
    model: str,
    image_path: str,
    style_prompt: str,
) -> str:
    image_data_url = to_data_url(image_path)

    response = client.responses.create(
        model=model,
        input=[
            {
                "role": "system",
                "content": [
                    {
                        "type": "input_text",
                        "text": (
                            "You are a radiology report writer for a benchmark that is scored "
                            "against reference reports using lexical overlap metrics. "
                            "Write in standard chest X-ray dataset style: short, factual, "
                            "conservative, and close to common reference phrasing."
                        ),
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": style_prompt},
                    {
                        "type": "input_text",
                        "text": (
                            "Analyze the image and produce one chest X-ray report paragraph. "
                            "Follow the primary template closely and preserve its wording when supported. "
                            "If the image appears normal, prefer a standard normal-report phrasing. "
                            "Keep the report concise and avoid rare synonyms."
                        ),
                    },
                    {"type": "input_image", "image_url": image_data_url},
                ],
            },
        ],
        temperature=0.2,
    )

    text = getattr(response, "output_text", "")
    if text:
        return text.strip()

    # Fallback parser for SDK variations
    try:
        parts = []
        for item in response.output:
            for content in item.content:
                if getattr(content, "type", "") in ("output_text", "text"):
                    parts.append(getattr(content, "text", ""))
        return "\n".join(p for p in parts if p).strip()
    except Exception:
        return ""


def select_test_samples(df: pd.DataFrame, n: int, random_state: int) -> pd.DataFrame:
    valid = df[df["image_path"].map(lambda p: isinstance(p, str) and Path(p).exists())].copy()
    if len(valid) <= n:
        return valid
    return valid.sample(n=n, random_state=random_state)


def _normalize_report_text(text: Any) -> str:
    if pd.isna(text):
        return ""
    return str(text).strip()


def compute_report_scores(result_df: pd.DataFrame) -> Dict[str, float]:
    required_cols = {"ground_truth_report", "generated_report"}
    missing = required_cols - set(result_df.columns)
    if missing:
        raise ValueError(f"Result CSV missing required columns: {sorted(missing)}")

    gts: Dict[int, List[Dict[str, str]]] = {}
    res: Dict[int, List[Dict[str, str]]] = {}

    for idx, row in enumerate(result_df.itertuples(index=False)):
        ground_truth_report = _normalize_report_text(getattr(row, "ground_truth_report", ""))
        generated_report = _normalize_report_text(getattr(row, "generated_report", ""))
        if not ground_truth_report or not generated_report:
            continue

        gts[idx] = [{"caption": ground_truth_report}]
        res[idx] = [{"caption": generated_report}]

    if not gts:
        raise RuntimeError("No valid report pairs found for scoring.")

    tokenizer = PTBTokenizer()
    tokenized_gts = tokenizer.tokenize(gts)
    tokenized_res = tokenizer.tokenize(res)

    bleu_scores, _ = Bleu(4).compute_score(tokenized_gts, tokenized_res, verbose=0)
    rouge_score, _ = Rouge().compute_score(tokenized_gts, tokenized_res)
    cider_score, _ = Cider().compute_score(tokenized_gts, tokenized_res)

    return {
        "num_scored_samples": float(len(gts)),
        "Bleu_1": float(bleu_scores[0]),
        "Bleu_2": float(bleu_scores[1]),
        "Bleu_3": float(bleu_scores[2]),
        "Bleu_4": float(bleu_scores[3]),
        "ROUGE_L": float(rouge_score),
        "CIDEr": float(cider_score),
    }


def save_score_summary(scores: Dict[str, float], csv_path: Path) -> Path:
    summary_path = csv_path.with_name(f"{csv_path.stem}{SUMMARY_SUFFIX}")
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(scores, f, indent=2, ensure_ascii=False)
    return summary_path


def print_score_summary(scores: Dict[str, float]) -> None:
    print("Final report comparison scores:")
    for key in ("num_scored_samples", "Bleu_1", "Bleu_2", "Bleu_3", "Bleu_4", "ROUGE_L", "CIDEr"):
        value = scores[key]
        if key == "num_scored_samples":
            print(f"{key}: {int(value)}")
        else:
            print(f"{key}: {value:.4f}")


def process_one(
    client: OpenAI,
    model: str,
    image_path: str,
    ground_truth_report: str,
    top_k: int,
) -> Dict[str, Any]:
    rag_data = retrieve_similar_cases(image_path=image_path, top_k=top_k)
    result = rag_data.get("result", {})
    similar_cases = result.get("similar_cases", []) if isinstance(result, dict) else []

    style_prompt = build_style_prompt(similar_cases)
    generated = generate_report(
        client=client,
        model=model,
        image_path=image_path,
        style_prompt=style_prompt,
    )

    retrieved_case_ids = [str(c.get("case_id", "")) for c in similar_cases]
    retrieved_reports = [str(c.get("report_excerpt", "")) for c in similar_cases]

    return {
        "image_path": image_path,
        "ground_truth_report": ground_truth_report,
        "generated_report": generated,
        "retrieved_case_ids": json.dumps(retrieved_case_ids, ensure_ascii=False),
        "retrieved_reports": json.dumps(retrieved_reports, ensure_ascii=False),
        "retrieval_message": result.get("message", "") if isinstance(result, dict) else "",
        "retrieval_found": result.get("total_found", 0) if isinstance(result, dict) else 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG style report benchmark")
    parser.add_argument("--csv-path", type=str, default=str(DEFAULT_CSV))
    parser.add_argument("--image-path", type=str, default="", help="Single image path to run")
    parser.add_argument("--num-samples", type=int, default=100, help="How many CSV samples to test")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--model", type=str, default=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"))
    parser.add_argument("--output", type=str, default="")
    parser.add_argument(
        "--score-input",
        type=str,
        default="",
        help="Existing result CSV to score only. Requires ground_truth_report and generated_report columns.",
    )
    args = parser.parse_args()

    ensure_project_import_path()

    if args.score_input:
        score_input_path = Path(args.score_input)
        if not score_input_path.exists():
            raise FileNotFoundError(f"Score input CSV not found: {score_input_path}")

        result_df = pd.read_csv(score_input_path)
        scores = compute_report_scores(result_df)
        summary_path = save_score_summary(scores, score_input_path)
        print(f"Scored existing result file: {score_input_path}")
        print_score_summary(scores)
        print(f"Saved score summary: {summary_path}")
        return

    # api_key = os.getenv("OPENAI_API_KEY", "").strip()
    api_key=""
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set.")

    csv_path = Path(args.csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    required_cols = {"image_path", "report_text"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing required columns: {sorted(missing)}")

    if args.image_path:
        img = args.image_path
        match = df[df["image_path"] == img]
        gt = match.iloc[0]["report_text"] if not match.empty else ""
        eval_df = pd.DataFrame([{"image_path": img, "report_text": gt}])
    else:
        eval_df = select_test_samples(df, n=args.num_samples, random_state=args.random_state)

    if eval_df.empty:
        raise RuntimeError("No valid samples found. Check image paths in CSV.")

    client = OpenAI(api_key=api_key)

    rows: List[Dict[str, Any]] = []
    total = len(eval_df)
    for i, row in enumerate(eval_df.itertuples(index=False), start=1):
        image_path = str(getattr(row, "image_path"))
        report_text = str(getattr(row, "report_text"))

        print(f"[{i}/{total}] processing: {image_path}")
        try:
            out = process_one(
                client=client,
                model=args.model,
                image_path=image_path,
                ground_truth_report=report_text,
                top_k=args.top_k,
            )
            rows.append(out)
        except Exception as e:
            print("the error is",e)
            rows.append(
                {
                    "image_path": image_path,
                    "ground_truth_report": report_text,
                    "generated_report": "",
                    "retrieved_case_ids": "[]",
                    "retrieved_reports": "[]",
                    "retrieval_message": f"error: {e}",
                    "retrieval_found": 0,
                }
            )

    result_df = pd.DataFrame(rows)
    DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.output:
        out_path = Path(args.output)
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = DEFAULT_OUTPUT_DIR / f"rag_style_report_eval_iu_{ts}.csv"

    result_df.to_csv(out_path, index=False)
    scores = compute_report_scores(result_df)
    summary_path = save_score_summary(scores, out_path)

    print(f"Saved: {out_path}")
    print(result_df[["image_path", "ground_truth_report", "generated_report"]].head(10).to_string(index=False))
    print_score_summary(scores)
    print(f"Saved score summary: {summary_path}")


if __name__ == "__main__":
    main()
