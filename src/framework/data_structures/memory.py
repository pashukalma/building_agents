''' Data Structure for episodic memory and formatted traces '''
import uuid
from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field, field_validator, model_validator, ConfigDict, field_serializer
from .agent import Task, TaskResult

class RecallMode(str, Enum):
  """
  Lookup modes for retrieval operations. Retrieval strategy used by BaseMemoryStore.recall()
  """
  RECENT = 'recent'
  SEARCH = 'search'

class EpisodeFormatMode(str, Enum):
  """
  Available serialisation modes for Episodic records.
  """
  XML = 'xml'
  CONCAT = 'concat'

class Episode(BaseModel):
    """
    A completed task to be stored in memory. An individual episodic memory instance detailing a full task execution rollout.

    Attributes:
        id_ (str): The unique episode identifier string.
        task (Task): The Task associated with this memory episode.
        rollout (str): Sequential step-by-step history log.
        result (TaskResult | None): The final result structure, if complete.
        error (Exception | str | None): Any errors encountered during runtime. Exception raised if task failed, or None or success. Persisted and read back as a string.
        metadata (dict[str, str]): Extra runtime metadata tags. Key-value annotations written at record time.
        completed_at (datetime): Timestamp of when the episode was completed.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)

    id_: str = Field(default_factory=lambda: str(uuid.uuid4()))
    task: Task
    rollout: str
    result: TaskResult | None = Field(default=None)
    error: Exception | str | None = Field(default=None)
    metadata: dict[str, str] = Field(default_factory=dict)
    completed_at: datetime = Field(default_factory=datetime.now)

    @staticmethod
    def _error_as_text(error: Exception | str) -> str:
      """
      Converts Exception instances to standard error strings. Pydantic cannot serialize Exception objects.

      Args:
          error (Exception | str): Error object to process.

      Returns:
          str: Serialized traceback message name and string representation.
      """
      if error is None or isinstance(error, str):
        return error
      return f'{type(error).__name__}: {error}'

    @field_serializer('error')
    def _serialize_error(self, error: Exception | str) -> str:
      """Serializes runtime error values cleanly for Pydantic exports."""
      return self._error_as_text(error)

    def format(
        self,
        node: EpisodeFormatMode = EpisodeFormatMode.XML,
        exclude: set[str] | None = None, **kwargs, ) -> str:
        """
        Formats this episode sequence into a structured text stream. Serialize error with the same text used by format.

        Args:
            node (EpisodeFormatMode): Format mechanism to output.
            exclude (set[str] | None): Set of parameter keys to filter from presentation.

        Returns:
            str: Formatted episode presentation text.
        """
        excluded = exclude if exclude is not None else {'id_', 'rollout'}
        if node == EpisodeFormatMode.CONCAT:
          return self._format_concat(excluded)
        return self._format_xml(excluded)

    def _format_xml(self, exclude: set[str] | None = None) -> str:
      """
      Transforms the episode parameters into XML tag blocks.

      Args:
          exclude (set[str] | None): Set of fields to exclude from printing.

      Returns:
          str: Generated string formatted in pseudo-XML standard.
      """
      lines = [' <episodes>']
      for field in Episode.model_fields:
        if field in exclude:
          continue
        if val := getattr(self, field):
          if field == 'metadata':
            for key, v in val.items():
              lines.append(f'  <metadata key="{key}">{v}</metadata>')
          elif field == 'completed_at':
            ts = val.strftime("%Y-%m-%d %H:%M:%S")
            lines.append(f'  <completed_at>{ts}</completed_at>')
          elif field == 'error':
            lines.append(f'  <error>{val}</error>')
          else:
            lines.append(f'  <{field}>{val}</{field}>')
      lines.append(' </episode>')
      return '\n'.join(lines)

    def _format_concat(self, exclude: set[str] | None = None) -> str:
      """
      Renders the fields as space-separated inline tag blocks.

      Args:
          exclude (set[str] | None): Fields to ignore.

      Returns:
          str: Space-separated parameter summaries.
      """
      parts = []
      for field in Episode.model_fields:
        if field in exclude:
          continue
        if val := getattr(self, field):
          if field == 'metadata':
            parts.extend(f'{key}={v}' for key, v in val.items())
          elif field == 'completed_at':
            ts = val.strftime("%Y-%m-%d %H:%M:%S")
            parts.append(f'completed_at {ts}')
          elif field == 'error':
            parts.append(f'error {self._error_as_task(val)}')
          else:
            parts.append(f'{field}: {val}')
      return ' '.join(parts)

    def __str__(self) -> str:
      """Renders default string version of the episode using XML layout."""
      return self.format(EpisodeFormatMode.XML)