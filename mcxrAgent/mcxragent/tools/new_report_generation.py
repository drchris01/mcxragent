from typing import Any, Dict, Optional, Tuple, Type
from pydantic import BaseModel, Field

import torch

from langchain_core.callbacks import (
    AsyncCallbackManagerForToolRun,
    CallbackManagerForToolRun,
)
from langchain_core.tools import BaseTool

from PIL import Image

from transformers import (
    BertTokenizer,
    ViTImageProcessor,
    VisionEncoderDecoderModel,
    GenerationConfig,
)

# Import the new skills
from ..skills.report_generation import StructuredReportSkill


class ChestXRayInput(BaseModel):
    """Input for chest X-ray analysis tools. Only supports JPG or PNG images."""

    image_path: str = Field(
        ..., description="Path to the radiology image file, only supports JPG or PNG images"
    )
    report_format: Optional[str] = Field(
        "structured",
        description="Format of the report to generate: 'structured', 'brief', 'detailed', or 'custom'"
    )
    custom_template: Optional[str] = Field(
        None,
        description="Custom template to use when report_format is 'custom'"
    )


class ChestXRayReportGeneratorTool(BaseTool):
    """Tool that generates comprehensive chest X-ray reports with both findings and impressions.

    This version now uses the skills system for enhanced functionality.
    """

    name: str = "chest_xray_report_generator"
    description: str = (
        "A tool that analyzes chest X-ray images and generates comprehensive radiology reports "
        "containing both detailed findings and impression summaries. Input should be the path "
        "to a chest X-ray image file. Output is a structured report with both detailed "
        "observations and key clinical conclusions. Now enhanced with skills system support."
    )
    device: Optional[str] = "cuda"
    args_schema: Type[BaseModel] = ChestXRayInput

    def __init__(self, cache_dir: str = "/media/desk16/zhiwei/.cache/huggingface/cxragent", device: Optional[str] = "cuda"):
        """Initialize the ChestXRayReportGeneratorTool with skills system."""
        super().__init__()
        self.skill = StructuredReportSkill(cache_dir=cache_dir, device=device)

    def _run(
        self,
        image_path: str,
        report_format: str = "structured",
        custom_template: Optional[str] = None,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> Tuple[str, Dict]:
        """Generate a comprehensive chest X-ray report using the skills system.

        Args:
            image_path (str): The path to the chest X-ray image file.
            report_format (str): Format of the report ('structured', 'brief', 'detailed', 'custom')
            custom_template (str, optional): Template when format is 'custom'
            run_manager (Optional[CallbackManagerForToolRun]): The callback manager.

        Returns:
            Tuple[str, Dict]: A tuple containing the complete report and metadata.
        """
        try:
            # Execute using the skills system
            skill_kwargs = {
                "image_path": image_path,
                "report_format": report_format
            }

            if custom_template:
                skill_kwargs["custom_template"] = custom_template

            result = self.skill.execute(**skill_kwargs)

            if result["status"] == "success":
                report = result["report"]
                metadata = result["metadata"]
            else:
                report = f"Error generating report: {result.get('error', 'Unknown error')}"
                metadata = {
                    "image_path": image_path,
                    "analysis_status": "failed",
                    "error": result.get('error', 'Unknown error'),
                }

            return report, metadata

        except Exception as e:
            return f"Error generating report: {str(e)}", {
                "image_path": image_path,
                "analysis_status": "failed",
                "error": str(e),
            }

    async def _arun(
        self,
        image_path: str,
        report_format: str = "structured",
        custom_template: Optional[str] = None,
        run_manager: Optional[AsyncCallbackManagerForToolRun] = None,
    ) -> Tuple[str, Dict]:
        """Asynchronously generate a comprehensive chest X-ray report."""
        return self._run(image_path, report_format, custom_template)