"""Errors for Agent Skills."""
from .core import LLMAgentsError, LLMAgentsWarning

class SkillsWarning(LLMAgentsWarning):
    """Base warning for all skill-related warnings."""

class SkillsError(LLMAgentsError):
    """Base error for all skill-related exceptions."""

class SkillValidationWarning(SkillsWarning):
    """Emitted when a skill has cosmetic issues but is still loaded."""

class SkillValidationError(SkillsError):
    """Raised when validating a skill produces an error."""

class SkillSkippedWarning(SkillsWarning):
    """Emitted when a skill is skipped due to a fatal validation error."""

# fatal issues
class MissingSkillMdError(SkillValidationError):
    """Raised when a skill directory does not contain a SKILL.md file."""

class InvalidFrontmatterError(SkillValidationError):
    """Raised when a SKILL.md file has invalid or unparseable frontmatter."""

class EmptySkillBodyError(SkillValidationError):
    """Raised when a SKILL.md file has no body content after the frontmatter."""

# cosmetic issues
class NameMismatchWarning(SkillValidationWarning):
    """Emitted when the skill name does not match its parent directory name."""

class NameTooLongWarning(SkillValidationWarning):
    """Emitted when the skill name exceeds 64 characters."""

class SkillShadowedWarning(SkillValidationWarning):
    """Emitted when a skill is shadowed and overridden."""
