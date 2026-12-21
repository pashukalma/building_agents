''' Data Structure for LLM Agent and Task Coordination '''
import uuid
from typing import Literal
from pydantic import BaseModel, Field

class Task(BaseModel):
    """
    Represents an user-initiated top-level instruction to be solved.
    A single task with an instruction.

    Attributes:
        id_ (str): Unique task identifier string.
        instruction (str): The objective statement of the task.
    """
    id_: str = Field(default_factory=lambda: str(uuid.uuid4()))
    instruction: str

    def __str__(self) -> str:
      """Returns the human-readable instruction statement of this task."""
      return self.instruction

class TaskStep(BaseModel):
    """
    A decomposed sub-step execution unit of a parent task.
    Represents a step within a task and its own instruction.

    Attributes:
        id_ (str): Unique sub-step identifier.
        task_id (str): The ID of the target parent task.
        instruction (str): Specific execution instructions for this step.
    """
    id_: str = Field(default_factory=lambda: str(uuid.uuid4()))
    task_id: str
    instruction: str = Field(
        description="The instruction for this step in the task")

    def __str__(self) -> str:
      """Returns the instruction text of the step."""
      return self.instruction

class TaskStepResult(BaseModel):
    """
    The outcome result payload from executing a specific TaskStep.

    Attributes:
        task_step_id (str): Reference to the executed TaskStep ID.
        content (str): The detailed output result text.
    """
    task_step_id: str
    content: str

    def __str__(self) -> str:
      """Returns the contents of the step's execution result."""
      return self.content

class TaskResult(BaseModel):
    """
    The final complete output result of a completed Task. The result of the final execution.

    Attributes:
        task_id (str): Reference to the parent Task ID.
        content (str): The final cumulative output content.
    """
    task_id: str
    content: str

    def __str__(self) -> str:
      """Returns the final consolidated output content."""
      return self.content

class NextStepDecision(BaseModel):
    """
    Structured LLM response for deciding whether to proceed with another step or finalize.

    Attributes:
        kind (Literal): Whether the agent chooses 'next_step' or 'final_result'.
        content (str): The step instruction or final result description.
    """
    kind: Literal['next_step', 'final_result']
    content: str = Field(
        description="The content of the next step or the final result",
    )

class RejectedTaskResult(BaseModel):
    """
    Represents a task result that was rejected by an evaluator or human checker.

    Attributes:
        failed_result_content (str): The original rejected content payload.
        feedback (str): Constructive details on why it was rejected.
    """
    failed_result_content: str
    feedback: str

class ApprovalResult(BaseModel):
    """
    Validation and feedback output from a QA check step. The outcome of the end of the loop human approval gate

    Attributes:
        approved (bool): Evaluates to True if the task passes execution criteria.
        feedback (str): Qualitative evaluation notes/reasons for rejection.
    """
    approved: bool
    feedback: str

    def __str__(self) -> str:
      """Returns approval status string."""
      if self.approved:
        return 'approved'
      return f'rejected: {self.feedback}'