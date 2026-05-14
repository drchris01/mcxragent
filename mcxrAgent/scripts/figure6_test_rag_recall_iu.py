#!/usr/bin/env python3
"""Evaluate RAG retrieval recall on IU annotation data.

This script samples N image-level examples from iu_annotation_promptmrg.json,
queries the RAG retriever, and reports Recall@K.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from medrax.rag import RAGConfig, RAGRetriever


@dataclass
class QueryItem:
    sample_id: str
    report_text: str
    image_path: Path
    split: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test RAG retrieval recall with random IU samples."
    )
    parser.add_argument(
        "--annotation-json",
        default="/media/desk16/zhiwei/paper_code/ahgnn_project/MedRAX/MedRAX3/data/iu_annotation_promptmrg.json",
        help="Path to iu_annotation_promptmrg.json.",
    )
    parser.add_argument(
        "--images-dir",
        default="/media/desk16/zhiwei/paper_code/ahgnn_project/MedRAX/MedRAX3/data/images",
        help="Base directory used to resolve relative image paths.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=100,
        help="Number of random image-level samples to evaluate.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible sampling.",
    )
    parser.add_argument(
        "--topk",
        default="1,3,5,10",
        help="Comma-separated K values for Recall@K (e.g. 1,5,10).",
    )
    parser.add_argument(
        "--mode",
        choices=["text", "image", "multimodal", "all"],
        default="all",
        help="Retrieval mode to evaluate.",
    )
    parser.add_argument(
        "--text-weight",
        type=float,
        default=0.5,
        help="Text weight for multimodal retrieval.",
    )
    parser.add_argument(
        "--split",
        default=None,
        help="Optional split filter (e.g. test/train/val).",
    )
    parser.add_argument(
        "--index-path",
        default="/media/desk16/zhiwei/paper_code/ahgnn_project/MedRAX/MedRAX3/scripts/data/rag_iu/faiss_index",
    )
    parser.add_argument(
        "--metadata-path",
        default="/media/desk16/zhiwei/paper_code/ahgnn_project/MedRAX/MedRAX3/scripts/data/rag_iu/metadata.json",
    )
    parser.add_argument(
        "--images-path",
        default="/media/desk16/zhiwei/paper_code/ahgnn_project/MedRAX/MedRAX3/scripts/data/rag_iu/images",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="Embedding device: cuda/cpu.",
    )
    parser.add_argument(
        "--save-sampled",
        default=None,
        help="Optional path to save sampled queries for reproducibility.",
    )
    return parser.parse_args()


def parse_topk(topk_str: str) -> List[int]:
    ks = []
    for x in topk_str.split(","):
        x = x.strip()
        if not x:
            continue
        k = int(x)
        if k <= 0:
            raise ValueError("All K in --topk must be > 0.")
        ks.append(k)
    if not ks:
        raise ValueError("No valid K parsed from --topk.")
    return sorted(set(ks))


def normalize_text(text: str) -> str:
    return " ".join(str(text).strip().lower().split())


def load_query_pool(annotation_json: Path, images_dir: Path, split: str | None) -> List[QueryItem]:
    with annotation_json.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("Expected annotation JSON to be a list.")

    pool: List[QueryItem] = []
    for item in data:
        sample_id = str(item.get("id", "unknown"))
        report_text = str(item.get("report", "")).strip()
        sample_split = str(item.get("split", "")).strip() or "unknown"

        if split and sample_split != split:
            continue
        if not report_text:
            continue

        image_paths = item.get("image_path", [])
        if not isinstance(image_paths, list):
            image_paths = [image_paths]

        for rel_image in image_paths:
            img_path = (images_dir / str(rel_image)).resolve()
            if not img_path.exists():
                continue
            pool.append(
                QueryItem(
                    sample_id=sample_id,
                    report_text=report_text,
                    image_path=img_path,
                    split=sample_split,
                )
            )
    return pool


def sample_queries(pool: Sequence[QueryItem], sample_size: int, seed: int) -> List[QueryItem]:
    if not pool:
        raise ValueError("No valid query items found after filtering.")
    n = min(sample_size, len(pool))
    rng = random.Random(seed)
    return rng.sample(list(pool), n)


def is_hit(query: QueryItem, retrieved_reports: Sequence[str]) -> bool:
    target = normalize_text(query.report_text)
    return any(normalize_text(r) == target for r in retrieved_reports)


def retrieve_reports(
    retriever: RAGRetriever,
    query: QueryItem,
    mode: str,
    max_k: int,
    text_weight: float,
) -> List[str]:
    if mode == "text":
        results = retriever.retrieve_by_text(query.report_text, top_k=max_k)
    elif mode == "image":
        results = retriever.retrieve_by_image(str(query.image_path), top_k=max_k)
    else:
        results = retriever.retrieve_by_multimodal(
            query_text=query.report_text,
            image_path=str(query.image_path),
            text_weight=text_weight,
            top_k=max_k,
        )
    return [r.case.report_text for r in results]


def eval_mode(
    retriever: RAGRetriever,
    queries: Sequence[QueryItem],
    ks: Sequence[int],
    mode: str,
    text_weight: float,
) -> Dict[int, float]:
    max_k = max(ks)
    hits = {k: 0 for k in ks}

    for i, q in enumerate(queries, 1):
        retrieved_reports = retrieve_reports(
            retriever=retriever,
            query=q,
            mode=mode,
            max_k=max_k,
            text_weight=text_weight,
        )

        for k in ks:
            if is_hit(q, retrieved_reports[:k]):
                hits[k] += 1

        if i % 10 == 0 or i == len(queries):
            print(f"[{mode}] processed {i}/{len(queries)}")

    total = len(queries)
    return {k: hits[k] / total for k in ks}


def main() -> None:
    args = parse_args()
    ks = parse_topk(args.topk)

    annotation_json = Path(args.annotation_json).expanduser().resolve()
    images_dir = Path(args.images_dir).expanduser().resolve()
    if not annotation_json.exists():
        raise FileNotFoundError(f"Annotation JSON not found: {annotation_json}")
    if not images_dir.exists():
        raise FileNotFoundError(f"Images dir not found: {images_dir}")

    pool = load_query_pool(annotation_json, images_dir, args.split)
    queries = sample_queries(pool, args.sample_size, args.seed)

    config = RAGConfig(
        index_path=args.index_path,
        metadata_path=args.metadata_path,
        images_path=args.images_path,
        device=args.device,
    )
    retriever = RAGRetriever(config)
    loaded = retriever.load()
    if not loaded:
        raise RuntimeError("Failed to load RAG index. Please import KB first.")

    print(f"Query pool size: {len(pool)}")
    print(f"Sampled queries: {len(queries)} (seed={args.seed})")
    print(f"Top-K list: {ks}")
    print(f"Metadata: {config.metadata_path}")
    print(f"Index: {config.index_path}")
    print()

    modes = [args.mode] if args.mode != "all" else ["text", "image", "multimodal"]
    all_results: Dict[str, Dict[int, float]] = {}
    for mode in modes:
        recall_at_k = eval_mode(
            retriever=retriever,
            queries=queries,
            ks=ks,
            mode=mode,
            text_weight=args.text_weight,
        )
        all_results[mode] = recall_at_k

    print("\nRecall Results")
    print("=" * 50)
    for mode in modes:
        print(f"Mode: {mode}")
        for k in ks:
            print(f"  Recall@{k}: {all_results[mode][k]:.4f}")
        print()

    if args.save_sampled:
        out = Path(args.save_sampled).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = [
            {
                "id": q.sample_id,
                "split": q.split,
                "report": q.report_text,
                "image_path": str(q.image_path),
            }
            for q in queries
        ]
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved sampled queries to: {out}")


if __name__ == "__main__":
    main()
