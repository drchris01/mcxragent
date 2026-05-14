# Auto-generated from benchmark_medrax.ipynb
from __future__ import annotations


# ===== Notebook Cell 0 =====
import operator
import warnings
from typing import *
import traceback
from pathlib import Path
import sys

import os
import torch
from dotenv import load_dotenv
from IPython.display import Image
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from transformers import logging
import matplotlib.pyplot as plt
import numpy as np
import re

import json
import base64
import mimetypes
from dataclasses import dataclass
import openai
import os
import glob
import time
import logging
from datetime import datetime
from tenacity import retry, wait_exponential, stop_after_attempt
from pprint import pformat

warnings.filterwarnings("ignore")
_ = load_dotenv()

# Avoid remote model fetch in restricted environments.
os.environ.setdefault("HF_HUB_OFFLINE", "1")

os.environ["OPENAI_MODEL"]="gpt-4.1-mini"
OPENAI_MODEL = "gpt-4.1-mini"
# Setup directory paths
ROOT = str((Path.cwd().resolve() / "..").resolve())
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
sys.path.insert(0, "/media/desk16/zhiwei/paper_code/ahgnn_project/MedRAX/MedRAX3")
from medrax.utils import *
from medrax.skills.base import SkillRegistry
from medrax.skills.image_analysis import (
    ImageAnalysisSkill,
    MultiModalAnalysisSkill,
    ClassificationSkill,
)
from medrax.skills.report_generation import CustomizableReportSkill

skill_registry = SkillRegistry()
_skills_ready = False

PROMPT_FILE = f"{ROOT}/medrax/docs/system_prompts.txt"
BENCHMARK_FILE = f"{ROOT}/benchmark/questions"
MODEL_DIR = f"/media/desk16/zhiwei/.cache/huggingface/cxragent"
FIGURES_DIR_CANDIDATES = ["/media/desk16/zhiwei/paper_code/ahgnn_project/MedRAX/MedRAX/figures", f"{ROOT}/benchmark/figures", f"{ROOT}/figures"]
FIGURES_DIR = next((p for p in FIGURES_DIR_CANDIDATES if os.path.isdir(p)), FIGURES_DIR_CANDIDATES[0])

USE_REMOTE_IMAGE_URLS = os.getenv("USE_REMOTE_IMAGE_URLS", "0").lower() in ("1", "true", "yes")
_IMAGE_DATA_URL_CACHE = {}

model_name = "medrax"
temperature = 0.2
medrax_logs = f"{ROOT}/experiments/medrax_logs"
os.makedirs(medrax_logs, exist_ok=True)
log_filename = f"{medrax_logs}/{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
logging.basicConfig(filename=log_filename, level=logging.INFO, format="%(message)s", force=True)
device = "cuda"

# ===== Notebook Cell 1 =====
def get_tools():
    from medrax.tools.report_generation import ChestXRayReportGeneratorTool
    from medrax.tools.classification import CaMCheXClassifierTool
    from medrax.tools.segmentation import ChestXRaySegmentationTool
    from medrax.tools.xray_vqa import XRayVQATool
    # from medrax.tools.llava_med import LlavaMedTool
    from medrax.tools.rag_retrieval import RAGRetrievalTool

    report_tool = ChestXRayReportGeneratorTool(cache_dir=MODEL_DIR, device=device)
    # xray_classification_tool = ChestXRayClassifierTool(device=device)
    xray_classification_tool =  CaMCheXClassifierTool(device=device)
    segmentation_tool = ChestXRaySegmentationTool(device=device)
    # grounding_tool = XRayPhraseGroundingTool(
    #     cache_dir=MODEL_DIR, temp_dir="temp", device=device, load_in_8bit=True
    # )
    xray_vqa_tool = XRayVQATool(cache_dir=MODEL_DIR, device=device)
    # llava_med_tool = LlavaMedTool(cache_dir=MODEL_DIR, device=device, load_in_8bit=True)

    # Initialize RAG retrieval tool
    rag_tool = RAGRetrievalTool()

    return [
        # report_tool,
        # xray_classification_tool,
        # segmentation_tool,
        # grounding_tool,
        # xray_vqa_tool,
        # llava_med_tool,
        rag_tool,
    ]


def get_skill_orchestration_tools():
    """
    Tool set for skill orchestration: RAG retrieval + classification + report generation.

    Uses lightweight wrappers with canonical tool names so the skill can reliably call:
    - rag_case_retrieval
    - camchex_chest_xray_classifier
    - chest_xray_report_generator
    """
    init_medrax_skills(cache_dir=MODEL_DIR, device=device)

    # Initialize RAG retrieval tool
    from medrax.tools.rag_retrieval import RAGRetrievalTool
    rag_tool = RAGRetrievalTool()

    @tool("rag_case_retrieval")
    def rag_case_retrieval(
        image_path: str,
        query_text: Optional[str] = None,
        top_k: int = 3,
    ) -> str:
        """Retrieve similar historical cases based on image or text query."""
        result, metadata = rag_tool._run(
            image_path=image_path,
            query_text=query_text,
            top_k=top_k,
        )
        return json.dumps(
            {
                "status": metadata.get("retrieval_status", "completed"),
                "similar_cases": result.get("similar_cases", []),
                "total_found": result.get("total_found", 0),
                "query_type": result.get("query_type", "image"),
                "message": result.get("message", "Retrieved similar cases"),
            },
            ensure_ascii=False,
        )

    @tool("camchex_chest_xray_classifier")
    def camchex_chest_xray_classifier(
        image_paths: List[str],
        clinical_indication: str = "No clinical history available.",
    ) -> str:
        """Classify chest X-ray images and return pathology probabilities."""
        if not image_paths:
            return json.dumps({"status": "error", "error": "image_paths is empty"}, ensure_ascii=False)
        result = skill_registry.execute_skill("image_classification", image_path=image_paths[0])
        return json.dumps(
            {
                "status": result.get("status", "unknown"),
                "clinical_indication": clinical_indication,
                "classification": result,
            },
            ensure_ascii=False,
        )

    @tool("chest_xray_report_generator")
    def chest_xray_report_generator(image_path: str) -> str:
        """Generate chest X-ray report containing findings/impression-like summary."""
        result = skill_registry.execute_skill(
            "customizable_report",
            image_path=image_path,
            report_format="clinical",
        )
        return json.dumps(result, ensure_ascii=False)

    return [rag_case_retrieval, camchex_chest_xray_classifier, chest_xray_report_generator]


def get_agent(tools, enable_skills: bool = False, skill_paths: Optional[List[Path]] = None):
    from medrax.agent import Agent

    prompts = load_prompts_from_file(PROMPT_FILE)
    prompt = prompts["MEDICAL_ASSISTANT"]
    final_tools = list(tools)

    if enable_skills:
        loader = FileSkillLoader(skill_paths=skill_paths)
        skills_prompt = loader.build_system_prompt(
            (
                "Skill usage policy:\n"
                "- Keep normal medical tools available.\n"
                "- If user request matches a skill description, call load_skill first.\n"
                "- After reading skill instructions, prioritize executing the concrete tools named in the skill instructions.\n"
                "- You may combine skill calls with standard tools when helpful."
            )
        )
        prompt = f"{prompt}\n\n{skills_prompt}"
        final_tools.extend(_build_real_skill_tools(loader))

    checkpointer = MemorySaver()
    # model = ChatOpenAI(model="gpt-4o", temperature=temperature, top_p=0.95)
    model = ChatOpenAI(model=OPENAI_MODEL, temperature=temperature, top_p=0.95)

    agent = Agent(
        model,
        tools=final_tools,
        log_tools=True,
        log_dir="logs",
        system_prompt=prompt,
        checkpointer=checkpointer,
    )
    thread = {"configurable": {"thread_id": "1"}}
    return agent, thread


def _load_local_image_as_data_url(image_path):
    if image_path in _IMAGE_DATA_URL_CACHE:
        return _IMAGE_DATA_URL_CACHE[image_path]

    mime_type, _ = mimetypes.guess_type(image_path)
    if not mime_type:
        mime_type = "image/jpeg"

    with open(image_path, "rb") as image_file:
        encoded = base64.b64encode(image_file.read()).decode("ascii")

    data_url = f"data:{mime_type};base64,{encoded}"
    _IMAGE_DATA_URL_CACHE[image_path] = data_url
    return data_url


def _find_local_image_path(case_id, subfig):
    case_dir = os.path.join(FIGURES_DIR, str(case_id))
    if not os.path.isdir(case_dir):
        return None

    figure_number = (subfig.get("number") or "").lower().replace("figure", "").strip()
    normalized = re.sub(r"[^0-9a-z]", "", figure_number)
    if not normalized:
        return None

    matches = sorted(glob.glob(os.path.join(case_dir, f"figure_{normalized}.*")))
    if matches:
        return matches[0]
    return None


def _build_image_url(case_id, subfig):
    local_path = _find_local_image_path(case_id, subfig)
    if local_path:
        return _load_local_image_as_data_url(local_path), local_path

    if USE_REMOTE_IMAGE_URLS and "url" in subfig:
        return subfig["url"], None

    return None, None


def run_medrax(agent, thread, prompt, image_urls=None):
    if image_urls is None:
        image_urls = []

    messages = [
        HumanMessage(
            content=[
                {"type": "text", "text": prompt},
            ]
            + [{"type": "image_url", "image_url": {"url": image_url}} for image_url in image_urls]
        )
    ]

    final_response = None
    for event in agent.workflow.stream({"messages": messages}, thread):
        print("EVENT:", event)  
        for v in event.values():
            final_response = v

    final_response = final_response["messages"][-1].content.strip()
    agent_state = agent.workflow.get_state(thread)

    return final_response, str(agent_state)

def init_medrax_skills(cache_dir=MODEL_DIR, device=device):
    """Initialize and list available MedRAX skills."""
    global _skills_ready
    if not _skills_ready:
        skill_registry.register(ImageAnalysisSkill())
        skill_registry.register(MultiModalAnalysisSkill())
        skill_registry.register(ClassificationSkill())
        skill_registry.register(CustomizableReportSkill())
        _skills_ready = True
    available = skill_registry.list_skills()
    print(f"Registered skills ({len(available)}): {available}")
    return available


def run_medrax_with_skills(prompt, image_path, skill_name="customizable_report", **skill_kwargs):
    """Execute MedRAX in skill mode by invoking one skill directly."""
    if not _skills_ready:
        init_medrax_skills()

    if not image_path:
        raise ValueError("image_path is required for skill mode")

    available = skill_registry.list_skills()
    if skill_name not in available:
        raise ValueError(f"Skill '{skill_name}' not found. Available skills: {available}")

    payload = {"image_path": image_path}
    payload.update(skill_kwargs)

    result = skill_registry.execute_skill(skill_name, **payload)

    return {
        "prompt": prompt,
        "skill_name": skill_name,
        "input": payload,
        "result": result,
    }


def example_report_skill(image_path, report_format="clinical"):
    """Concrete report-generation skill example."""
    return run_medrax_with_skills(
        prompt="Generate a chest X-ray report with skill mode.",
        image_path=image_path,
        skill_name="customizable_report",
        report_format=report_format,
    )


@dataclass
class FileSkillMetadata:
    """Level 1 metadata discovered from SKILL.md frontmatter."""

    name: str
    description: str
    skill_path: Path

    def to_prompt_line(self) -> str:
        return f"- **{self.name}**: {self.description}"


@dataclass
class FileSkillContent:
    """Level 2 detailed skill instructions."""

    metadata: FileSkillMetadata
    instructions: str


class FileSkillLoader:
    """Filesystem skill loader following skills-agent-proto pattern."""

    def __init__(self, skill_paths: Optional[List[Path]] = None):
        self.skill_paths = skill_paths or [
            Path.cwd() / ".claude" / "skills",
            Path.home() / ".claude" / "skills",
        ]
        self._metadata_cache: Dict[str, FileSkillMetadata] = {}

    def scan_skills(self) -> List[FileSkillMetadata]:
        skills: List[FileSkillMetadata] = []
        seen = set()

        for base_path in self.skill_paths:
            if not base_path.exists():
                continue

            for skill_dir in base_path.iterdir():
                if not skill_dir.is_dir():
                    continue
                skill_md = skill_dir / "SKILL.md"
                if not skill_md.exists():
                    continue

                md = self._parse_skill_metadata(skill_md)
                if md and md.name not in seen:
                    skills.append(md)
                    seen.add(md.name)
                    self._metadata_cache[md.name] = md

        return skills

    def _parse_skill_metadata(self, skill_md_path: Path) -> Optional[FileSkillMetadata]:
        try:
            content = skill_md_path.read_text(encoding="utf-8")
        except Exception:
            return None

        fm = re.match(r"^---\s*\n(.*?)\n---\s*\n", content, flags=re.DOTALL)
        if not fm:
            return None

        frontmatter = fm.group(1)
        name = ""
        description = ""
        for line in frontmatter.splitlines():
            line = line.strip()
            if not line or ":" not in line:
                continue
            k, v = line.split(":", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k == "name":
                name = v
            elif k == "description":
                description = v

        if not name:
            return None

        return FileSkillMetadata(name=name, description=description, skill_path=skill_md_path.parent)

    def load_skill(self, skill_name: str) -> Optional[FileSkillContent]:
        md = self._metadata_cache.get(skill_name)
        if not md:
            self.scan_skills()
            md = self._metadata_cache.get(skill_name)
        if not md:
            return None

        skill_md = md.skill_path / "SKILL.md"
        try:
            content = skill_md.read_text(encoding="utf-8")
        except Exception:
            return None

        body = re.sub(r"^---\s*\n.*?\n---\s*\n", "", content, flags=re.DOTALL).strip()
        return FileSkillContent(metadata=md, instructions=body)

    def build_system_prompt(self, base_prompt: str) -> str:
        skills = self.scan_skills()
        if not skills:
            return base_prompt + "\n\nNo filesystem skills discovered."
        skills_lines = "\n".join(s.to_prompt_line() for s in skills)
        return (
            f"{base_prompt}\n\n"
            "Available Skills (Level 1 metadata):\n"
            f"{skills_lines}\n\n"
            "When user request matches one skill, call load_skill(skill_name) first."
        )


def _extract_text_content(content: Any) -> str:
    """Normalize message content to plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    chunks.append(item.get("text", ""))
            else:
                chunks.append(str(item))
        return "\n".join(c for c in chunks if c)
    return str(content)


def _build_real_skill_tools(loader: FileSkillLoader):
    """Create real tool-calling tools for the agent."""

    @tool
    def load_skill(skill_name: str) -> str:
        """
        Load a skill's detailed instructions from SKILL.md.
        """
        skill = loader.load_skill(skill_name)
        if not skill:
            available = ", ".join(s.name for s in loader.scan_skills()) or "(none)"
            return f"[FAILED] Skill '{skill_name}' not found. Available: {available}"
        return (
            f"[OK]\n\n# Skill: {skill_name}\n\n"
            f"{skill.instructions}\n\n"
            f"Skill directory: {skill.metadata.skill_path}"
        )

    @tool
    def execute_medrax_skill(skill_name: str, image_path: str, report_format: str = "clinical") -> str:
        """
        Execute runtime MedRAX skill.

        For 'medrax-report-generator' and 'medrax-report-generator-enhanced', this runs customizable_report.
        """
        if skill_name not in ["medrax-report-generator", "medrax-report-generator-enhanced"]:
            return json.dumps(
                {"status": "error", "error": f"Unsupported skill_name: {skill_name}"},
                ensure_ascii=False,
            )
        result = run_medrax_with_skills(
            prompt="Generate report via real tool-calling agent",
            image_path=image_path,
            skill_name="customizable_report",
            report_format=report_format,
        )
        return json.dumps(result, ensure_ascii=False)

    return [load_skill, execute_medrax_skill]


def _read_new_tool_logs(existing_logs: set[str]) -> List[Dict[str, Any]]:
    """Read tool-call entries generated during current run."""
    collected: List[Dict[str, Any]] = []
    for log_path in sorted(Path("logs").glob("tool_calls_*.json")):
        if str(log_path) in existing_logs:
            continue
        try:
            payload = json.loads(log_path.read_text(encoding="utf-8"))
            if isinstance(payload, list):
                collected.extend(payload)
        except Exception:
            continue
    return collected


def run_medrax_skills_agent(
    request: str,
    image_path: Optional[str] = None,
    report_format: str = "clinical",
    skill_paths: Optional[List[Path]] = None,
) -> Dict[str, Any]:
    """
    Real agent tool-calling flow:
    - Level 1: filesystem skill metadata in system prompt
    - Level 2: model calls load_skill
    - Level 3: model calls rag_case_retrieval -> camchex_chest_xray_classifier -> chest_xray_report_generator
    """
    tools = get_skill_orchestration_tools()
    agent, thread = get_agent(tools, enable_skills=True, skill_paths=skill_paths)

    prompt = request
    if image_path:
        prompt += (
            f"\n\nimage_path: {image_path}\nreport_format: {report_format}\n"
            "Strict workflow requirement:\n"
            "1) First call load_skill with the appropriate skill name ('medrax-report-generator' or 'medrax-report-generator-enhanced').\n"
            "2) Then call rag_case_retrieval with image_path to retrieve similar cases.\n"
            "3) Then call camchex_chest_xray_classifier with image_paths=[image_path].\n"
            "4) Then call chest_xray_report_generator with image_path.\n"
            "5) Finally synthesize retrieved cases + classification + report into one final answer following clinical report standards."
        )

    existing_logs = {str(p) for p in Path("logs").glob("tool_calls_*.json")}
    final_response, _ = run_medrax(agent=agent, thread=thread, prompt=prompt, image_urls=[])
    tool_calls = _read_new_tool_logs(existing_logs)
    called_names = [t.get("name", "") for t in tool_calls]
    required = ["load_skill", "rag_case_retrieval", "camchex_chest_xray_classifier", "chest_xray_report_generator"]
    required_called = {name: (name in called_names) for name in required}

    return {
        "status": "success",
        "system_prompt": agent.system_prompt,
        "tool_calls": tool_calls,
        "required_tools_called": required_called,
        "final_response": final_response,
    }


SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def discover_image_paths(path_str: str) -> List[Path]:
    """Resolve a single image file or all image files under a directory."""
    if not path_str:
        raise ValueError("image path or directory path is required")

    input_path = Path(path_str).expanduser().resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Path does not exist: {input_path}")

    if input_path.is_file():
        if input_path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image file: {input_path}")
        return [input_path]

    image_paths = sorted(
        p for p in input_path.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise ValueError(f"No supported image files found in directory: {input_path}")
    return image_paths


def build_report_output_path(image_path: Path) -> Path:
    """Save each report next to the source image with a deterministic name."""
    return image_path.with_name(f"{image_path.stem}_report.json")


def save_report_result(image_path: Path, result: Dict[str, Any], request: str, report_format: str) -> Path:
    output_path = build_report_output_path(image_path)
    payload = {
        "image_path": str(image_path),
        "report_path": str(output_path),
        "request": request,
        "report_format": report_format,
        "generated_at": datetime.now().isoformat(),
        "result": result,
    }
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path


def run_batch_report_generation(
    request: str,
    image_path: str,
    report_format: str = "clinical",
    skill_paths: Optional[List[Path]] = None,
) -> List[Dict[str, Any]]:
    """Generate one report per image and save it beside the image."""
    image_paths = discover_image_paths(image_path)
    batch_results: List[Dict[str, Any]] = []

    print(f"Discovered {len(image_paths)} image(s) under: {Path(image_path).expanduser().resolve()}")
    # image_paths = image_paths[:10]
    for index, current_image_path in enumerate(image_paths, start=1):
        print(f"[{index}/{len(image_paths)}] Generating report for {current_image_path}")
        try:
            result = run_medrax_skills_agent(
                request=request,
                image_path=str(current_image_path),
                report_format=report_format,
                skill_paths=skill_paths,
            )
            output_path = save_report_result(current_image_path, result, request, report_format)
            batch_results.append(
                {
                    "image_path": str(current_image_path),
                    "output_path": str(output_path),
                    "status": result.get("status", "unknown"),
                }
            )
            print(f"Saved report to {output_path}")
        except Exception as exc:
            error_result = {
                "status": "error",
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
            output_path = save_report_result(current_image_path, error_result, request, report_format)
            batch_results.append(
                {
                    "image_path": str(current_image_path),
                    "output_path": str(output_path),
                    "status": "error",
                    "error": str(exc),
                }
            )
            print(f"Failed for {current_image_path}: {exc}")
            print(f"Saved error report to {output_path}")

    return batch_results

# ===== Notebook Cell 2 =====
def create_multimodal_request(question_data, case_details, case_id, question_id, agent, thread):
    # Parse required figures
    try:
        # Try multiple ways of parsing figures
        if isinstance(question_data["figures"], str):
            try:
                required_figures = json.loads(question_data["figures"])
            except json.JSONDecodeError:
                required_figures = [question_data["figures"]]
        elif isinstance(question_data["figures"], list):
            required_figures = question_data["figures"]
        else:
            required_figures = [str(question_data["figures"])]
    except Exception as e:
        print(f"Error parsing figures: {e}")
        required_figures = []

    # Ensure each figure starts with "Figure "
    required_figures = [
        fig if fig.startswith("Figure ") else f"Figure {fig}" for fig in required_figures
    ]

    subfigures = []
    for figure in required_figures:
        # Handle both regular figures and those with letter suffixes
        base_figure_num = "".join(filter(str.isdigit, figure))
        figure_letter = "".join(filter(str.isalpha, figure.split()[-1])) or None

        # Find matching figures in case details
        matching_figures = [
            case_figure
            for case_figure in case_details.get("figures", [])
            if case_figure["number"] == f"Figure {base_figure_num}"
        ]

        if not matching_figures:
            print(f"No matching figure found for {figure} in case {case_id}")
            continue

        for case_figure in matching_figures:
            # If a specific letter is specified, filter subfigures
            if figure_letter:
                matching_subfigures = [
                    subfig
                    for subfig in case_figure.get("subfigures", [])
                    if subfig.get("number", "").lower().endswith(figure_letter.lower())
                    or subfig.get("label", "").lower() == figure_letter.lower()
                ]
                subfigures.extend(matching_subfigures)
            else:
                # If no letter specified, add all subfigures
                subfigures.extend(case_figure.get("subfigures", []))

    # Add images to content
    figure_prompt = ""
    image_urls = []
    resolved_image_paths = []

    for subfig in subfigures:
        if "number" in subfig:
            subfig_number = subfig["number"].lower().strip().replace(" ", "_") + ".jpg"
            subfig_path = os.path.join(FIGURES_DIR, case_id, subfig_number)
            figure_prompt += f"{subfig_number} located at {subfig_path}\n"

        image_url, local_path = _build_image_url(case_id, subfig)
        if image_url:
            image_urls.append(image_url)
            if local_path:
                resolved_image_paths.append(local_path)
        else:
            if USE_REMOTE_IMAGE_URLS:
                print(f"Subfigure missing URL: {subfig}")
            else:
                print(f"No local image found for subfigure: {subfig}")

    # If we have images, enhance the prompt to indicate that RAG retrieval should be performed first
    rag_instruction = ""
    if resolved_image_paths:
        # Mention that similar cases should be retrieved first using RAG
        rag_instruction = (
            "Before performing classification, use the rag_case_retrieval tool to find "
            "similar historical cases based on the provided X-ray image. "
            "Consider the retrieved cases when forming your final assessment. "
        )

    prompt = (
        f"Answer this question correctly using chain of thought reasoning and "
        "carefully evaluating choices. Solve using our own vision and reasoning and then"
        "use tools to complement your reasoning. Trust your own judgement over any tools.\n"
        f"{rag_instruction}{question_data['question']}\n{figure_prompt}"
    )

    try:
        start_time = time.time()

        final_response, agent_state = run_medrax(
            agent=agent, thread=thread, prompt=prompt, image_urls=image_urls
        )
        model_answer, agent_state = run_medrax(
            agent=agent,
            thread=thread,
            prompt="If you had to choose the best option, only respond with the letter of choice (only one of A, B, C, D, E, F)",
        )
        duration = time.time() - start_time

        log_entry = {
            "case_id": case_id,
            "question_id": question_id,
            "timestamp": datetime.now().isoformat(),
            "model": model_name,
            "temperature": temperature,
            "duration": round(duration, 2),
            "usage": "",
            "cost": 0,
            "raw_response": final_response,
            "model_answer": model_answer.strip(),
            "correct_answer": question_data["answer"][0],
            "input": {
                "messages": prompt,
                "question_data": {
                    "question": question_data["question"],
                    "explanation": question_data["explanation"],
                    "metadata": question_data.get("metadata", {}),
                    "figures": question_data["figures"],
                },
                "image_urls": image_urls,
                "resolved_image_paths": resolved_image_paths,
                "image_captions": [subfig.get("caption", "") for subfig in subfigures],
            },
            "agent_state": agent_state,
        }
        logging.info(json.dumps(log_entry))
        return final_response, model_answer.strip()

    except Exception as e:
        log_entry = {
            "case_id": case_id,
            "question_id": question_id,
            "timestamp": datetime.now().isoformat(),
            "model": model_name,
            "temperature": temperature,
            "status": "error",
            "error": str(e),
            "cost": 0,
            "input": {
                "messages": prompt,
                "question_data": {
                    "question": question_data["question"],
                    "explanation": question_data["explanation"],
                    "metadata": question_data.get("metadata", {}),
                    "figures": question_data["figures"],
                },
                "image_urls": image_urls,
                "resolved_image_paths": resolved_image_paths,
                "image_captions": [subfig.get("caption", "") for subfig in subfigures],
            },
        }
        logging.info(json.dumps(log_entry))
        print(f"Error processing case {case_id}, question {question_id}: {str(e)}")
        return "", ""


def load_benchmark_questions(case_id):
    benchmark_dir = "../benchmark/questions"
    return glob.glob(f"{benchmark_dir}/{case_id}/{case_id}_*.json")


def count_total_questions():
    total_cases = len(glob.glob("../benchmark/questions/*"))
    total_questions = sum(
        len(glob.glob(f"../benchmark/questions/{case_id}/*.json"))
        for case_id in os.listdir("../benchmark/questions")
    )
    return total_cases, total_questions


def main(tools, enable_skills: bool = False, skill_paths: Optional[List[Path]] = None):
    with open("../data/eurorad_metadata.json", "r") as file:
        data = json.load(file)

    total_cases, total_questions = count_total_questions()
    cases_processed = 0
    questions_processed = 0
    skipped_questions = 0

    print(f"Beginning benchmark evaluation for model {model_name} with temperature {temperature}\n")

    for case_id, case_details in data.items():
        # if int(case_details["case_id"]) <= 17158:
        #     continue

        print(f"----------------------------------------------------------------")
        agent, thread = get_agent(tools, enable_skills=enable_skills, skill_paths=skill_paths)

        question_files = load_benchmark_questions(case_id)
        if not question_files:
            continue

        cases_processed += 1
        for question_file in question_files:
            with open(question_file, "r") as file:
                question_data = json.load(file)
                question_id = os.path.basename(question_file).split(".")[0]

            # agent, thread = get_agent(tools)
            questions_processed += 1
            final_response, model_answer = create_multimodal_request(
                question_data, case_details, case_id, question_id, agent, thread
            )

            # Handle cases where response is None
            if final_response is None:
                skipped_questions += 1
                print(f"Skipped question: Case ID {case_id}, Question ID {question_id}")
                continue

            print(
                f"Progress: Case {cases_processed}/{total_cases}, Question {questions_processed}/{total_questions}"
            )
            print(f"Case ID: {case_id}")
            print(f"Question ID: {question_id}")
            print(f"Final Response: {final_response}")
            print(f"Model Answer: {model_answer}")
            print(f"Correct Answer: {question_data['answer']}")
            print(f"----------------------------------------------------------------\n")

    print(f"\nBenchmark Summary:")
    print(f"Total Cases Processed: {cases_processed}")
    print(f"Total Questions Processed: {questions_processed}")
    print(f"Total Questions Skipped: {skipped_questions}")

# ===== Notebook Cell 3 =====
# Notebook had an eager benchmark run here. Keep script import-safe and
# execute benchmark only through CLI --mode benchmark.

# ===== Notebook Cell 4 =====
# Skill mode quickstart moved to CLI-only execution in __main__.


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="MedRAX benchmark script converted from notebook")

    parser.add_argument(
        "--request",
        default="Please use the skill to complete the following: first classify, then generate a report, and finally integrate into a final conclusion.",
    )
    parser.add_argument(
        "--image-path",
        default="/media/desk16/zhiwei/paper_code/ahgnn_project/MedRAX/MedRAX3/experiments/data/MIA",
        help="Single image file or directory containing images",
    )
    parser.add_argument("--report-format", default="clinical")
    parser.add_argument("--enable-skills", action="store_true", help="Enable filesystem skills in benchmark agent")
    args = parser.parse_args()

    result = run_batch_report_generation(
        request=args.request,
        image_path=args.image_path,
        report_format=args.report_format,
    )
    print(f"Skill directories searched: {Path.cwd() / '.claude' / 'skills'} ; {Path.home() / '.claude' / 'skills'}")
    print(pformat(result))
