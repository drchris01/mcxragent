from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import re
import shutil
import sys
import traceback
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

# Setup path for local medrax package
ROOT = str((Path.cwd().resolve() / "..").resolve())
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from medrax.tools import XRayPhraseGroundingTool

load_dotenv()

# Keep default model configurable via env
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
MODEL_DIR = "/media/desk16/zhiwei/.cache/huggingface/cxragent"
GROUNDING_CACHE_DIR = "/media/desk16/zhiwei/paper_code/ahgnn_project/MedRAX/MedRAX3/maira-2"
DEFAULT_EXCEL = "/media/desk16/zhiwei/paper_code/ahgnn_project/MedRAX/MedRAX3/experiments/data/MIA-Dx_14class_results.xlsx"
DEFAULT_IMAGE_DIR = "/media/desk16/zhiwei/paper_code/ahgnn_project/MedRAX/MedRAX3/experiments/data/MIA"
DEFAULT_RESULTS_DIR = "/media/desk16/zhiwei/paper_code/ahgnn_project/MedRAX/MedRAX3/experiments/results/mia_14class_eval"

ALLOWED_CLASSES = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Effusion",
    "Emphysema",
    "Fibrosis",
    "Hernia",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pleural Thickening",
    "Pneumonia",
    "Pneumothorax",
]
ALLOWED_CLASS_SET = set(ALLOWED_CLASSES)

FINDING_PHRASE_MAP = {
    "Atelectasis": "肺不张",
    "Cardiomegaly": "心影增大",
    "Consolidation": "肺实变",
    "Edema": "肺水肿",
    "Effusion": "胸腔积液",
    "Emphysema": "肺气肿",
    "Fibrosis": "肺纤维化",
    "Hernia": "膈疝",
    "Infiltration": "浸润影",
    "Mass": "肿块影",
    "Nodule": "肺结节",
    "Pleural Thickening": "胸膜增厚",
    "Pneumonia": "肺炎",
    "Pneumothorax": "气胸",
}


@dataclass
class GroundingRecord:
    phrase: str
    status: str
    boxes_count: int
    visualization_path: Optional[str]
    error: Optional[str] = None


@dataclass
class CaseResult:
    index: int
    dx_id: str
    image_path: str
    gt_labels: List[str]
    description: str
    llm_visual_observations: List[str]
    llm_thought_process: str
    llm_abnormal_findings: List[str]
    llm_predicted_labels: List[str]
    llm_needs_grounding: bool
    llm_grounding_phrases: List[str]
    llm_final_disease_type: str
    grounding_calls: List[Dict[str, Any]]
    grounding_visualizations: List[str]
    classification_correct: bool
    precision: float
    recall: float
    f1: float
    analysis_reasonable: bool


def get_grounding_tool(device: str = "cuda") -> Optional[XRayPhraseGroundingTool]:
    attempts = []
    if device:
        attempts.append(device)
    if "cpu" not in attempts:
        attempts.append("cpu")

    for dev in attempts:
        try:
            return XRayPhraseGroundingTool(
                cache_dir=GROUNDING_CACHE_DIR,
                temp_dir="temp",
                device=dev,
                load_in_8bit=True,
            )
        except Exception:
            try:
                return XRayPhraseGroundingTool(
                    cache_dir=GROUNDING_CACHE_DIR,
                    temp_dir="temp",
                    device=dev,
                    load_in_8bit=False,
                )
            except Exception:
                continue
    return None


def build_llm(temperature: float = 0.1) -> ChatOpenAI:
    return ChatOpenAI(model=OPENAI_MODEL, temperature=temperature, top_p=0.95)


def load_image_as_data_url(image_path: str) -> str:
    mime_type, _ = mimetypes.guess_type(image_path)
    if not mime_type:
        mime_type = "image/jpeg"
    with open(image_path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def find_image_path(image_dir: str, dx_id: str) -> Optional[str]:
    for ext in [".JPG", ".jpg", ".png", ".PNG", ".jpeg", ".JPEG", ".bmp", ".BMP"]:
        p = os.path.join(image_dir, f"{dx_id}{ext}")
        if os.path.exists(p):
            return p
    return None


def normalize_label_name(label: str) -> str:
    txt = (label or "").strip()
    txt = re.sub(r"\s+", " ", txt)
    txt = txt.title()
    # Keep canonical casing for pleural thickening
    if txt.lower() == "pleural thickening":
        return "Pleural Thickening"
    return txt


def parse_labels(label_text: str) -> List[str]:
    if not isinstance(label_text, str):
        return []
    parts = [normalize_label_name(x) for x in label_text.split("|")]
    labels = [x for x in parts if x in ALLOWED_CLASS_SET]
    # deduplicate while preserving order
    seen: Set[str] = set()
    out: List[str] = []
    for l in labels:
        if l not in seen:
            out.append(l)
            seen.add(l)
    return out


def parse_json_from_text(text: str) -> Dict[str, Any]:
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        pass

    m = re.search(r"\{[\s\S]*\}", text)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {}


def rule_based_fallback(description: str) -> Dict[str, Any]:
    desc = (description or "").lower()
    keyword_map = {
        "Atelectasis": ["不张", "atelecta"],
        "Cardiomegaly": ["心影增大", "心脏增大", "cardiomeg"],
        "Consolidation": ["实变", "consolid"],
        "Edema": ["水肿", "edema"],
        "Effusion": ["积液", "effusion", "胸腔少量液体"],
        "Emphysema": ["肺气肿", "emphysema"],
        "Fibrosis": ["纤维化", "fibrosis"],
        "Hernia": ["疝", "hernia"],
        "Infiltration": ["浸润", "斑片影", "片状影", "infiltrat"],
        "Mass": ["肿块", "占位", "mass"],
        "Nodule": ["结节", "nodule"],
        "Pleural Thickening": ["胸膜增厚", "pleural thick"],
        "Pneumonia": ["肺炎", "pneumonia", "感染"],
        "Pneumothorax": ["气胸", "pneumothorax"],
    }
    predicted: List[str] = []
    for label, kws in keyword_map.items():
        if any(k in desc for k in kws):
            predicted.append(label)
    if not predicted and ("异常" in desc or "病变" in desc):
        predicted = ["Infiltration"]

    abnormal_findings = [FINDING_PHRASE_MAP.get(x, x) for x in predicted]
    return {
        "visual_observations": ["无法访问大模型视觉接口，降级为基于文本描述的规则提取。"],
        "thought_process": "外部大模型连接失败，采用本地规则从影像描述关键词提取病变类型并生成多标签结果。",
        "abnormal_findings": abnormal_findings,
        "predicted_labels": predicted,
        "needs_grounding": len(predicted) > 0,
        "grounding_phrases": abnormal_findings,
        "final_disease_type": "|".join(predicted),
    }


def call_llm_analysis(llm: ChatOpenAI, image_path: str, description: str) -> Dict[str, Any]:
    data_url = load_image_as_data_url(image_path)
    system_prompt = (
        "你是胸片辅助诊断专家。请根据输入图像+影像描述，完成14类疾病分类。"
        "你必须严格输出 JSON，不要输出任何额外文本。"
        "允许类别仅有: " + ", ".join(ALLOWED_CLASSES) + "。"
    )
    user_prompt = (
        "任务要求:\n"
        "1) 先独立观察图像，不依赖文字描述，输出 visual_observations（至少4条，必须包含解剖部位+侧别+影像征象，如'右下肺斑片状高密度影'）。\n"
        "2) 在 visual_observations 基础上，结合影像描述给出具体分析过程 thought_process（80字以上，体现你自己的读图判断）。\n"
        "3) 给出异常发现 abnormal_findings(短语数组)。\n"
        "4) 给出 predicted_labels(类别数组，仅允许上面14类，可多标签)。\n"
        "5) 若存在异常，needs_grounding=true，并提供 grounding_phrases(适合定位的短语数组)。\n"
        "6) final_disease_type 用'|'连接 predicted_labels。\n"
        "7) 输出 JSON schema:"
        "{\"visual_observations\":[str],\"thought_process\":str,\"abnormal_findings\":[str],\"predicted_labels\":[str],"
        "\"needs_grounding\":bool,\"grounding_phrases\":[str],\"final_disease_type\":str}.\n\n"
        f"影像描述:\n{description}"
    )

    msg = HumanMessage(
        content=[
            {"type": "text", "text": user_prompt},
            {"type": "image_url", "image_url": {"url": data_url}},
        ]
    )
    try:
        rsp = llm.invoke([SystemMessage(content=system_prompt), msg])
        parsed = parse_json_from_text(rsp.content if isinstance(rsp.content, str) else str(rsp.content))
        if parsed:
            return parsed
    except Exception:
        pass
    return rule_based_fallback(description)


def sanitize_prediction(raw: Dict[str, Any]) -> Dict[str, Any]:
    predicted = raw.get("predicted_labels", [])
    if not isinstance(predicted, list):
        predicted = []
    predicted = [normalize_label_name(str(x)) for x in predicted]
    predicted = [x for x in predicted if x in ALLOWED_CLASS_SET]

    # fallback: parse final_disease_type if predicted missing
    if not predicted and isinstance(raw.get("final_disease_type"), str):
        predicted = parse_labels(raw["final_disease_type"])

    visual_observations = raw.get("visual_observations", [])
    if not isinstance(visual_observations, list):
        visual_observations = []
    visual_observations = [str(x).strip() for x in visual_observations if str(x).strip()]

    abnormal_findings = raw.get("abnormal_findings", [])
    if not isinstance(abnormal_findings, list):
        abnormal_findings = []
    abnormal_findings = [str(x).strip() for x in abnormal_findings if str(x).strip()]

    thought_process = str(raw.get("thought_process", "")).strip()

    needs_grounding = bool(raw.get("needs_grounding", False))
    grounding_phrases = raw.get("grounding_phrases", [])
    if not isinstance(grounding_phrases, list):
        grounding_phrases = []
    grounding_phrases = [str(x).strip() for x in grounding_phrases if str(x).strip()]

    if predicted and not grounding_phrases:
        grounding_phrases = [FINDING_PHRASE_MAP.get(x, x) for x in predicted]
    if predicted and not needs_grounding:
        needs_grounding = True

    final_disease_type = "|".join(predicted)

    return {
        "visual_observations": visual_observations,
        "thought_process": thought_process,
        "abnormal_findings": abnormal_findings,
        "predicted_labels": predicted,
        "needs_grounding": needs_grounding,
        "grounding_phrases": grounding_phrases,
        "final_disease_type": final_disease_type,
    }


def run_grounding(
    grounding_tool: Optional[XRayPhraseGroundingTool],
    image_path: str,
    phrases: List[str],
    output_dir: str,
    dx_id: str,
) -> Tuple[List[GroundingRecord], List[str]]:
    records: List[GroundingRecord] = []
    saved_viz_paths: List[str] = []
    if grounding_tool is None:
        for phrase in phrases:
            records.append(
                GroundingRecord(
                    phrase=phrase,
                    status="error",
                    boxes_count=0,
                    visualization_path=None,
                    error="Grounding tool unavailable on current runtime.",
                )
            )
        return records, saved_viz_paths

    for i, phrase in enumerate(phrases):
        try:
            result = grounding_tool._run(image_path=image_path, phrase=phrase, max_new_tokens=300)
            output_dict: Dict[str, Any]
            if isinstance(result, tuple):
                output_dict = result[0] if isinstance(result[0], dict) else {}
            else:
                output_dict = result if isinstance(result, dict) else {}

            viz_src = output_dict.get("visualization_path")
            predictions = output_dict.get("predictions", [])
            boxes_count = 0
            if isinstance(predictions, list):
                for pred in predictions:
                    coords = ((pred or {}).get("bounding_boxes") or {}).get("image_coordinates", [])
                    if isinstance(coords, list):
                        boxes_count += len(coords)

            viz_dst = None
            if viz_src and os.path.exists(viz_src):
                viz_dst = os.path.join(output_dir, f"grounded_{dx_id}_{i+1}.png")
                shutil.copy2(viz_src, viz_dst)
                saved_viz_paths.append(viz_dst)

            records.append(
                GroundingRecord(
                    phrase=phrase,
                    status="success",
                    boxes_count=boxes_count,
                    visualization_path=viz_dst,
                )
            )
        except Exception as e:
            records.append(
                GroundingRecord(
                    phrase=phrase,
                    status="error",
                    boxes_count=0,
                    visualization_path=None,
                    error=str(e),
                )
            )
    return records, saved_viz_paths


def calc_metrics(pred: List[str], gt: List[str]) -> Tuple[bool, float, float, float]:
    p_set, g_set = set(pred), set(gt)
    inter = len(p_set & g_set)
    precision = inter / len(p_set) if p_set else 0.0
    recall = inter / len(g_set) if g_set else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return p_set == g_set, precision, recall, f1


def check_analysis_reasonable_basic(
    visual_observations: List[str],
    thought_process: str,
    abnormal_findings: List[str],
) -> bool:
    if len(visual_observations) < 3:
        return False
    if len(thought_process) < 20:
        return False
    if not abnormal_findings:
        return False
    return True


def check_grounding_effective(needs_grounding: bool, grounding_records: List[GroundingRecord]) -> bool:
    if not needs_grounding:
        return True
    if not grounding_records:
        return False
    return any(r.status == "success" and r.boxes_count > 0 for r in grounding_records)


def select_records(df: pd.DataFrame, image_dir: str, num_samples: int) -> List[Tuple[int, pd.Series, str]]:
    selected: List[Tuple[int, pd.Series, str]] = []
    for idx, row in df.iterrows():
        dx_id = str(row.get("DX编号", "")).strip()
        if not dx_id:
            continue
        image_path = find_image_path(image_dir, dx_id)
        if not image_path:
            continue
        selected.append((idx, row, image_path))
        if num_samples > 0 and len(selected) >= num_samples:
            break
    return selected


def run_pipeline(
    excel_path: str,
    image_dir: str,
    results_dir: str,
    num_samples: int,
    device: str,
) -> Dict[str, Any]:
    os.makedirs(results_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(results_dir, f"run_{ts}")
    grounded_dir = os.path.join(run_dir, "grounded_images")
    os.makedirs(grounded_dir, exist_ok=True)

    df = pd.read_excel(excel_path)
    required_cols = ["DX编号", "影像描述", "14类疾病分类"]
    for c in required_cols:
        if c not in df.columns:
            raise ValueError(f"Excel缺少必要列: {c}")

    selected = select_records(df, image_dir, num_samples)
    if not selected:
        raise RuntimeError("未找到可用样本(图片路径解析失败)")

    llm = build_llm(temperature=0.1)
    grounding_tool = get_grounding_tool(device=device)

    all_results: List[CaseResult] = []

    print(f"Stage 1/2: 全量LLM分析与分类 ({len(selected)} 例)")
    for rank, (idx, row, image_path) in enumerate(selected, start=1):
        dx_id = str(row["DX编号"]).strip()
        description = str(row["影像描述"]).strip()
        gt_labels = parse_labels(str(row["14类疾病分类"]))

        print(f"[{rank}/{len(selected)}] DX编号={dx_id} | image={os.path.basename(image_path)}")

        try:
            raw_llm = call_llm_analysis(llm=llm, image_path=image_path, description=description)
            llm_out = sanitize_prediction(raw_llm)
        except Exception as e:
            traceback.print_exc()
            llm_out = {
                "visual_observations": [],
                "thought_process": f"LLM调用失败: {e}",
                "abnormal_findings": [],
                "predicted_labels": [],
                "needs_grounding": False,
                "grounding_phrases": [],
                "final_disease_type": "",
            }

        correct, precision, recall, f1 = calc_metrics(llm_out["predicted_labels"], gt_labels)
        basic_reasonable = check_analysis_reasonable_basic(
            visual_observations=llm_out["visual_observations"],
            thought_process=llm_out["thought_process"],
            abnormal_findings=llm_out["abnormal_findings"],
        )

        case_result = CaseResult(
            index=int(idx),
            dx_id=dx_id,
            image_path=image_path,
            gt_labels=gt_labels,
            description=description,
            llm_visual_observations=llm_out["visual_observations"],
            llm_thought_process=llm_out["thought_process"],
            llm_abnormal_findings=llm_out["abnormal_findings"],
            llm_predicted_labels=llm_out["predicted_labels"],
            llm_needs_grounding=llm_out["needs_grounding"],
            llm_grounding_phrases=llm_out["grounding_phrases"],
            llm_final_disease_type=llm_out["final_disease_type"],
            grounding_calls=[],
            grounding_visualizations=[],
            classification_correct=correct,
            precision=round(precision, 4),
            recall=round(recall, 4),
            f1=round(f1, 4),
            analysis_reasonable=basic_reasonable,
        )
        all_results.append(case_result)

    # Only ground cases that are both correctly classified and analytically reasonable.
    candidates = [
        r
        for r in all_results
        if r.classification_correct and r.analysis_reasonable and r.llm_needs_grounding and r.llm_grounding_phrases
    ]
    print(f"Stage 2/2: 对候选合格样例执行grounding ({len(candidates)} 例)")
    for rank, r in enumerate(candidates, start=1):
        print(f"[Ground {rank}/{len(candidates)}] DX编号={r.dx_id}")
        grounding_records, grounding_visualizations = run_grounding(
            grounding_tool=grounding_tool,
            image_path=r.image_path,
            phrases=r.llm_grounding_phrases[:4],
            output_dir=grounded_dir,
            dx_id=r.dx_id,
        )
        r.grounding_calls = [asdict(x) for x in grounding_records]
        r.grounding_visualizations = grounding_visualizations
        r.analysis_reasonable = r.analysis_reasonable and check_grounding_effective(
            needs_grounding=r.llm_needs_grounding,
            grounding_records=grounding_records,
        )

    good_examples = [
        r
        for r in all_results
        if r.classification_correct and r.analysis_reasonable and len(r.grounding_visualizations) > 0
    ]

    summary = {
        "run_time": datetime.now().isoformat(),
        "excel_path": excel_path,
        "image_dir": image_dir,
        "num_requested": num_samples,
        "num_processed": len(all_results),
        "num_grounding_candidates": len(candidates),
        "num_good_examples": len(good_examples),
        "classification_accuracy": round(
            sum(1 for r in all_results if r.classification_correct) / len(all_results), 4
        )
        if all_results
        else 0.0,
        "avg_f1": round(sum(r.f1 for r in all_results) / len(all_results), 4) if all_results else 0.0,
        "run_dir": run_dir,
    }

    results_json_path = os.path.join(run_dir, "all_results.json")
    summary_json_path = os.path.join(run_dir, "summary.json")
    good_json_path = os.path.join(run_dir, "good_examples.json")
    good_csv_path = os.path.join(run_dir, "good_examples.csv")

    with open(results_json_path, "w", encoding="utf-8") as f:
        json.dump([asdict(x) for x in all_results], f, ensure_ascii=False, indent=2)
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(good_json_path, "w", encoding="utf-8") as f:
        json.dump([asdict(x) for x in good_examples], f, ensure_ascii=False, indent=2)

    pd.DataFrame(
        [
            {
                "dx_id": r.dx_id,
                "image_path": r.image_path,
                "gt_labels": "|".join(r.gt_labels),
                "predicted_labels": "|".join(r.llm_predicted_labels),
                "classification_correct": r.classification_correct,
                "analysis_reasonable": r.analysis_reasonable,
                "f1": r.f1,
                "grounded_images": "|".join(r.grounding_visualizations),
                "llm_visual_observations": " | ".join(r.llm_visual_observations),
                "llm_thought_process": r.llm_thought_process,
                "llm_abnormal_findings": "|".join(r.llm_abnormal_findings),
                "llm_final_disease_type": r.llm_final_disease_type,
            }
            for r in good_examples
        ]
    ).to_csv(good_csv_path, index=False, encoding="utf-8-sig")

    return {
        "summary": summary,
        "all_results_path": results_json_path,
        "summary_path": summary_json_path,
        "good_examples_json": good_json_path,
        "good_examples_csv": good_csv_path,
    }


def main():
    parser = argparse.ArgumentParser(description="MIA 14类胸片: LLM+Ground工具+分类校验")
    parser.add_argument("--excel-path", default=DEFAULT_EXCEL)
    parser.add_argument("--image-dir", default=DEFAULT_IMAGE_DIR)
    parser.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--num-samples", type=int, default=10, help="<=0 表示全量运行")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    outcome = run_pipeline(
        excel_path=args.excel_path,
        image_dir=args.image_dir,
        results_dir=args.results_dir,
        num_samples=args.num_samples,
        device=args.device,
    )

    print("\n=== 运行完成 ===")
    print(json.dumps(outcome["summary"], ensure_ascii=False, indent=2))
    print(f"all_results: {outcome['all_results_path']}")
    print(f"summary: {outcome['summary_path']}")
    print(f"good_examples_json: {outcome['good_examples_json']}")
    print(f"good_examples_csv: {outcome['good_examples_csv']}")


if __name__ == "__main__":
    main()
