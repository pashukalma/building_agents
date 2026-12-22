"""Skills module."""
from ..data_structures.skills import SkillScope
from ..tools.default import PythonInterpreterTool, ReadFileTool
from .skills import Skill

TOOLS_FOR_SKILL_RESOURCES: list = [ReadFileTool(), PythonInterpreterTool()]
"""Tools for reading and executing files referenced in skill resource subdirs."""

__all__ = ["Skill", "SkillScope", "TOOLS_FOR_SKILL_RESOURCES"]
