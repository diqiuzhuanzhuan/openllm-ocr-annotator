# SPDX-FileCopyrightText: 2025 Loong Ma
# SPDX-License-Identifier: MIT

# read the prompt template from a file


from pathlib import Path
import yaml
from typing import Dict, Optional
import re
from openllm_ocr_annotator.utils.logger import setup_logger

logger = setup_logger(__name__)


class PromptManager:
    """Manager for handling prompt templates with variable substitution."""

    def __init__(self, prompt_path: Optional[str] = None):
        if prompt_path is None:
            root_dir = Path(__file__).parent.parent.parent.parent
            prompt_path = root_dir / "examples" / "prompt_templates.yaml"

        self.config_path = prompt_path
        self.is_prompt_directory = Path(prompt_path).is_dir()
        self.load_config()
        self.default_variables = self.config.get("variables", {})

    def load_config(self) -> None:
        path = Path(self.config_path)
        if self.is_prompt_directory:
            self.config = {
                "system": (path / "system.txt").read_text(encoding="utf-8"),
                "user": (path / "user.txt").read_text(encoding="utf-8"),
            }
            return

        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {self.config_path}")

        with path.open("r") as f:
            self.config = yaml.safe_load(f)

    def _replace_variables(self, template: str, variables: Dict[str, str]) -> str:
        """Replace template variables with actual values.

        Args:
            template: Template string containing {{variable}} placeholders
            variables: Dictionary of variable names and their values

        Returns:
            String with variables replaced
        """
        for key, value in variables.items():
            pattern = r"\{\{" + re.escape(key) + r"\}\}"
            template = re.sub(pattern, value, template)
        return template

    def get_prompt(
        self,
        annotator_type: str,
        task: str,
        variables: Optional[Dict[str, str]] = None,
    ) -> Dict[str, str]:
        """Get prompt template and substitute variables.

        Args:
            annotator_type: Annotator type (e.g., 'curator')
            task: Task name (e.g., 'vision_extraction')
            variables: Dictionary of variable names and values for substitution

        Returns:
            Dict containing processed system and user prompts
        """
        # Get base template
        if self.is_prompt_directory:
            template = self.config
        elif annotator_type in self.config and task in self.config[annotator_type]:
            template = self.config[annotator_type][task]
        elif "default" in self.config and task in self.config["default"]:
            template = self.config["default"][task]
            logger.warning(
                "Using default prompt template for task %s because no template "
                "exists for annotator type %s.",
                task,
                annotator_type,
            )
        else:
            raise ValueError(
                f"No template found for annotator_type={annotator_type}, task={task}"
            )

        # merge default variables with custom variables
        merged_variables = self.default_variables.copy()
        if variables:
            merged_variables.update(variables)

        # Process variables in both system and user prompts
        return {
            "system": self._replace_variables(template["system"], merged_variables),
            "user": self._replace_variables(template["user"], merged_variables),
        }
