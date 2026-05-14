from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Type
from pydantic import BaseModel


class SkillInput(BaseModel):
    """Base input schema for skills"""
    pass


class Skill(ABC):
    """Base class for all skills in the MedRAX system"""

    name: str = "base_skill"
    description: str = "Base skill description"
    args_schema: Type[BaseModel] = SkillInput

    def __init__(self):
        """Initialize the skill"""
        pass

    @abstractmethod
    def execute(self, **kwargs) -> Dict[str, Any]:
        """Execute the skill with the given parameters

        Args:
            **kwargs: Input parameters for the skill

        Returns:
            Dictionary containing the result and any metadata
        """
        pass

    def validate_input(self, **kwargs) -> bool:
        """Validate the input parameters for the skill

        Args:
            **kwargs: Input parameters to validate

        Returns:
            True if input is valid, False otherwise
        """
        try:
            # Validate using Pydantic schema if available
            if hasattr(self, 'args_schema') and self.args_schema:
                self.args_schema(**kwargs)
            return True
        except Exception:
            return False

    def format_output(self, result: Any) -> str:
        """Format the output result in a standardized way

        Args:
            result: Raw result from the skill execution

        Returns:
            Formatted output string
        """
        if isinstance(result, dict):
            return str(result)
        return str(result)


class SkillRegistry:
    """Registry to manage all available skills"""

    def __init__(self):
        self._skills = {}

    def register(self, skill: Skill) -> None:
        """Register a skill in the registry

        Args:
            skill: Instance of the skill to register
        """
        self._skills[skill.name] = skill

    def get_skill(self, name: str) -> Optional[Skill]:
        """Get a skill by name

        Args:
            name: Name of the skill to retrieve

        Returns:
            Skill instance if found, None otherwise
        """
        return self._skills.get(name)

    def list_skills(self) -> list:
        """List all registered skill names

        Returns:
            List of all registered skill names
        """
        return list(self._skills.keys())

    def execute_skill(self, name: str, **kwargs) -> Optional[Dict[str, Any]]:
        """Execute a skill by name with given parameters

        Args:
            name: Name of the skill to execute
            **kwargs: Parameters to pass to the skill

        Returns:
            Skill result if successful, None otherwise
        """
        skill = self.get_skill(name)
        if not skill:
            raise ValueError(f"Skill '{name}' not found in registry")

        if not skill.validate_input(**kwargs):
            raise ValueError(f"Invalid input for skill '{name}'")

        return skill.execute(**kwargs)


# Global skill registry instance
skill_registry = SkillRegistry()