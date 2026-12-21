''' Data structures for skills formatting and metadata scoping '''
from enum import Enum
from pydantic import BaseModel, Field, ConfigDict, model_validator, field_validator

class SkillsScope(str, Enum):
  """
  Defines the visibility or scope of a given skill.

  Attributes:
      PROJECT: Bound to the specific project environment.
      USER: Globally bound to the user profile.
  """
  PROJECT = 'project'
  USER = 'user'

class SkillFormatter(BaseModel):
  """
  Handles formatting, metadata management, and validation for skills config files. Parsed formatted of the metadata from a skills file.

  Attributes:
      name (str): The unique, non-empty display name of the skill.
      description (str): A detailed description of what the skill does.
      license (str | None): Optional licensing terms.
      compatibility (str | None): Optional system or framework compatibility specs.
      metadata (dict[str, str] | None): Optional unstructured key-value metadata.
      allowed_tools (str | None): comma-separated string mapping allowed tools.
  """
  model_config = ConfigDict(populate_by_name=True)

  name: str
  description: str
  license: str | None = None
  compatibility: str | None = None
  metadata: dict[str, str] | None = None
  allowed_tools: str | None = Field(default=None, alias="allowed-tools")

  @field_validator('name', 'description')
  @classmethod
  def must_be_nonempty(cls, val: str) -> str:
    '''
    Validates that a string field is not empty, whitespace-only, or None.

    Args:
        val (str): The string value to validate.

    Returns:
        str: The validated, original string.

    Raises:
        ValueError: If the input is empty or contains only whitespace.
    '''
    if not val or not val.strip():
      raise ValueError('must not be empty')
    return val

  @model_validator(mode='after')
  def validate_non_empty(self) -> 'SkillFormatter':
    '''
    Cross-field validator ensuring both name and description are populated post-initialization.

    Returns:
        SkillFormatter: The fully validated instance.

    Raises:
        ValueError: If either field is left blank.
    '''
    if not self.name or not self.name.strip():
      raise ValueError('name must not be empty')
    if not self.description or not self.description.strip():
      raise ValueError('description must not be empty')
    return self