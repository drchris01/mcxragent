from typing import Any, Dict, Optional
from pydantic import Field
import torch
from PIL import Image
from transformers import (
    BertTokenizer,
    ViTImageProcessor,
    VisionEncoderDecoderModel,
    GenerationConfig,
)
from ..skills.base import Skill, SkillInput


class ChestXRayReportGenerationSkillInput(SkillInput):
    """Input for chest X-ray report generation skills"""
    image_path: str = Field(..., description="Path to the chest X-ray image file")
    report_format: Optional[str] = Field(
        "structured",
        description="Format of the report to generate: 'structured', 'brief', 'detailed', or 'custom'"
    )
    custom_template: Optional[str] = Field(
        None,
        description="Custom template to use when report_format is 'custom'"
    )


class StructuredReportSkill(Skill):
    """Generates structured medical reports"""

    name = "structured_report"
    description = "Generates structured medical reports with standardized sections"
    args_schema = ChestXRayReportGenerationSkillInput

    def __init__(self, cache_dir: str = "/media/desk16/zhiwei/.cache/huggingface/cxragent", device: Optional[str] = "cuda"):
        super().__init__()
        self.cache_dir = cache_dir
        self.device = torch.device(device) if device else "cuda"

        # Initialize models (similar to the original tool)
        try:
            # Initialize findings model
            self.findings_model = VisionEncoderDecoderModel.from_pretrained(
                "IAMJB/chexpert-mimic-cxr-findings-baseline", cache_dir=self.cache_dir
            ).eval()
            self.findings_tokenizer = BertTokenizer.from_pretrained(
                "IAMJB/chexpert-mimic-cxr-findings-baseline", cache_dir=self.cache_dir
            )
            self.findings_processor = ViTImageProcessor.from_pretrained(
                "IAMJB/chexpert-mimic-cxr-findings-baseline", cache_dir=self.cache_dir
            )

            # Initialize impression model
            self.impression_model = VisionEncoderDecoderModel.from_pretrained(
                "IAMJB/chexpert-mimic-cxr-impression-baseline", cache_dir=self.cache_dir
            ).eval()
            self.impression_tokenizer = BertTokenizer.from_pretrained(
                "IAMJB/chexpert-mimic-cxr-impression-baseline", cache_dir=self.cache_dir
            )
            self.impression_processor = ViTImageProcessor.from_pretrained(
                "IAMJB/chexpert-mimic-cxr-impression-baseline", cache_dir=self.cache_dir
            )

            # Move models to device
            self.findings_model = self.findings_model.to(self.device)
            self.impression_model = self.impression_model.to(self.device)

            # Default generation arguments
            self.generation_args = {
                "num_return_sequences": 1,
                "max_length": 128,
                "use_cache": True,
                "beam_width": 2,
            }
        except Exception as e:
            print(f"Warning: Could not initialize models: {e}")
            self.findings_model = None
            self.impression_model = None

    def _process_image(self, image_path: str, processor, model) -> torch.Tensor:
        """Process the input image for a specific model."""
        image = Image.open(image_path).convert("RGB")
        pixel_values = processor(image, return_tensors="pt").pixel_values

        expected_size = model.config.encoder.image_size
        actual_size = pixel_values.shape[-1]

        if expected_size != actual_size:
            pixel_values = torch.nn.functional.interpolate(
                pixel_values,
                size=(expected_size, expected_size),
                mode="bilinear",
                align_corners=False,
            )

        pixel_values = pixel_values.to(self.device)

        return pixel_values

    def _generate_report_section(self, pixel_values, model, tokenizer) -> str:
        """Generate a report section using the specified model."""
        if self.generation_args is None:
            return "Model not initialized properly"

        generation_config = GenerationConfig(
            **{
                **self.generation_args,
                "bos_token_id": model.config.bos_token_id,
                "eos_token_id": model.config.eos_token_id,
                "pad_token_id": model.config.pad_token_id,
                "decoder_start_token_id": tokenizer.cls_token_id,
            }
        )

        generated_ids = model.generate(pixel_values, generation_config=generation_config)

        return tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

    def execute(self, **kwargs) -> Dict[str, Any]:
        """Execute the structured report generation

        Args:
            **kwargs: Contains image_path and report_format

        Returns:
            Dictionary with the generated report and metadata
        """
        image_path = kwargs.get('image_path')
        report_format = kwargs.get('report_format', 'structured')

        # If models are not initialized, return error
        if not self.findings_model or not self.impression_model:
            return {
                "status": "error",
                "error": "Models not initialized properly",
                "report": None,
                "format": report_format
            }

        try:
            # Process image for both models
            findings_pixels = self._process_image(
                image_path, self.findings_processor, self.findings_model
            )
            impression_pixels = self._process_image(
                image_path, self.impression_processor, self.impression_model
            )

            # Generate both sections
            with torch.inference_mode():
                findings_text = self._generate_report_section(
                    findings_pixels, self.findings_model, self.findings_tokenizer
                )
                impression_text = self._generate_report_section(
                    impression_pixels, self.impression_model, self.impression_tokenizer
                )

            # Format based on requested format
            if report_format == "brief":
                report = f"BRIEF CXR REPORT:\nImpression: {impression_text[:100]}..."
            elif report_format == "detailed":
                report = (
                    "DETAILED CHEST X-RAY REPORT\n\n"
                    f"FINDINGS:\n{findings_text}\n\n"
                    f"IMPRESSION:\n{impression_text}\n\n"
                    f"TECHNIQUE: PA and lateral chest radiographs\n"
                    f"COMPARISON: No prior studies available\n"
                )
            elif report_format == "custom":
                custom_template = kwargs.get('custom_template', "")
                report = custom_template.format(findings=findings_text, impression=impression_text)
            else:  # structured (default)
                report = (
                    "CHEST X-RAY REPORT\n\n"
                    f"FINDINGS:\n{findings_text}\n\n"
                    f"IMPRESSION:\n{impression_text}"
                )

            result = {
                "status": "success",
                "report": report,
                "format": report_format,
                "sections": {
                    "findings": findings_text,
                    "impression": impression_text
                },
                "image_path": image_path,
                "metadata": {
                    "analysis_status": "completed",
                    "sections_generated": ["findings", "impression"],
                }
            }

        except Exception as e:
            result = {
                "status": "error",
                "error": str(e),
                "report": None,
                "format": report_format
            }

        return result


class CustomizableReportSkill(Skill):
    """Generates customizable medical reports based on templates"""

    name = "customizable_report"
    description = "Generates medical reports with customizable format and content"
    args_schema = ChestXRayReportGenerationSkillInput

    def __init__(self):
        super().__init__()
        # Initialize with common report templates
        self.templates = {
            "standard": "{findings}\n\nIMPRESSION:\n{impression}",
            "radiology": "FINDINGS:\n{findings}\n\nIMPRESSION:\n{impression}\n\nATTENDING: Dr. Smith",
            "clinical": "CLINICAL INDICATION: Chest pain\n\nFINDINGS:\n{findings}\n\nASSESSMENT:\n{impression}",
            "summary": "SUMMARY:\n- Findings: {findings}\n- Conclusion: {impression}"
        }

    def execute(self, **kwargs) -> Dict[str, Any]:
        """Execute the customizable report generation

        Args:
            **kwargs: Contains image_path, report_format, and optional custom_template

        Returns:
            Dictionary with the generated report and metadata
        """
        image_path = kwargs.get('image_path')
        report_format = kwargs.get('report_format', 'standard')
        custom_template = kwargs.get('custom_template')

        # For this skill, we simulate the report generation
        # In a real implementation, this would call the appropriate model

        # Simulated findings and impression
        findings = "The lungs are clear bilaterally. The cardiac silhouette and mediastinal contours are normal. The diaphragm and visualized bony structures are unremarkable."
        impression = "Normal chest radiograph."

        # Select template
        if report_format == "custom" and custom_template:
            template = custom_template
        elif report_format in self.templates:
            template = self.templates[report_format]
        else:
            template = self.templates["standard"]

        # Generate report using template
        report = template.format(findings=findings, impression=impression)

        result = {
            "status": "success",
            "report": report,
            "format": report_format,
            "template_used": template,
            "image_path": image_path,
            "metadata": {
                "analysis_status": "completed with simulated data",
                "sections_generated": ["findings", "impression"],
            }
        }

        return result