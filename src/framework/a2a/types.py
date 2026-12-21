from pydantic import BaseModel
from typing import List, Optional, Any
from enum import IntEnum

class Part(BaseModel):
    text: Optional[str] = None

class Artifact(BaseModel):
    parts: List[Part] = []

class Message(BaseModel):
    parts: List[Part] = []

class TaskState(IntEnum):
    TASK_STATE_UNKNOWN = 0
    TASK_STATE_COMPLETED = 1
    TASK_STATE_INPUT_REQUIRED = 2
    TASK_STATE_WORKING = 3
    TASK_STATE_FAILED = 4

class TaskStatus(BaseModel):
    state: int
    message: Optional[Message] = None

class Task(BaseModel):
    id: str
    status: TaskStatus
    artifacts: List[Artifact] = []

A2ATask = Task

class StreamResponse(BaseModel):
    message: Optional[Message] = None
    task: Optional[Task] = None

    def WhichOneof(self, field: str) -> str:
        if self.message is not None:
            return "message"
        if self.task is not None:
            return "task"
        return ""

class AgentCard(BaseModel):
    name: str
    description: str
    supported_interfaces: list[Any] = []
    skills: list[Any] = []

class TaskForce(BaseModel):
    agents: list[AgentCard] = []
    objective: str
