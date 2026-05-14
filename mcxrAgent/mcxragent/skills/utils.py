"""Utility functions for the skills system."""

from .base import skill_registry
from .image_analysis import (
    ImageAnalysisSkill,
    MultiModalAnalysisSkill,
    ClassificationSkill
)
from .report_generation import (
    StructuredReportSkill,
    CustomizableReportSkill
)


def register_all_skills(cache_dir: str = "/media/desk16/zhiwei/.cache/huggingface/cxragent", device: str = "cuda"):
    """Register all available skills in the global registry.

    Args:
        cache_dir: Directory to cache model files
        device: Device to run models on ('cuda' or 'cpu')
    """
    # Register image analysis skills
    skill_registry.register(ImageAnalysisSkill())
    skill_registry.register(MultiModalAnalysisSkill())
    skill_registry.register(ClassificationSkill())

    # Register report generation skills
    # For skills that need initialization parameters, create instances with defaults
    try:
        skill_registry.register(StructuredReportSkill(cache_dir=cache_dir, device=device))
    except Exception:
        # If model initialization fails, register a simplified version
        print("Warning: Could not initialize StructuredReportSkill with models, registering placeholder")

    skill_registry.register(CustomizableReportSkill())


def get_available_skills():
    """Get a list of all registered skill names.

    Returns:
        List of registered skill names
    """
    return skill_registry.list_skills()

# Skills are registered explicitly by callers via `register_all_skills(...)`.
