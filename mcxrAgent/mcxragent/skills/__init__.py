"""Skills module for the Medical Agent."""

# Import base classes
from .base import Skill, SkillRegistry, skill_registry

# Import all specific skills
from .image_analysis import (
    ImageAnalysisSkill,
    MultiModalAnalysisSkill,
    ClassificationSkill
)

from .report_generation import (
    StructuredReportSkill,
    CustomizableReportSkill
)

# Import utilities
from .utils import register_all_skills, get_available_skills

__all__ = [
    # Base classes
    'Skill',
    'SkillRegistry',
    'skill_registry',

    # Image analysis skills
    'ImageAnalysisSkill',
    'MultiModalAnalysisSkill',
    'ClassificationSkill',

    # Report generation skills
    'StructuredReportSkill',
    'CustomizableReportSkill',

    # Utilities
    'register_all_skills',
    'get_available_skills',
]