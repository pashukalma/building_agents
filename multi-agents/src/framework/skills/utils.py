"""Utility functions for skills."""
from pathlib import Path

from ..data_structures.skills import SkillScope
from .constants import SKILL_SUBDIR

def get_skills_path(scope: SkillScope) -> Path:
    """Return the skill directory to scan for a given scope."""
    base = Path.cwd() if scope == SkillScope.PROJECT else Path.home()
    return base / SKILL_SUBDIR