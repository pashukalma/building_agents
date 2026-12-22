"""Data Structure for episodic memory and formatted traces."""

from datetime import datetime, timezone
from enum import Enum
import uuid
from xml.sax.saxutils import escape

from pydantic import BaseModel, ConfigDict, Field, field_serializer

from .agent import Task, TaskResult


class RecallMode(str, Enum):
    """Lookup modes for retrieval operations used by BaseMemoryStore.recall()."""

    RECENT = "recent"
    SEARCH = "search"


class EpisodeFormatMode(str, Enum):
    """Available serialization modes for Episodic records."""

    XML = "xml"
    CONCAT = "concat"


class Episode(BaseModel):
    """
    A completed task to be stored in memory. An individual episodic memory
    instance detailing a full task execution rollout.

    Attributes:
        id_ (str): The unique episode identifier string.
        task (Task): The Task associated with this memory episode.
        rollout (str): Sequential step-by-step history log.
        result (TaskResult | None): The final result structure, if complete.
        error (Exception | str | None): Exception raised if task failed, or None
            on success. Persisted and read back as a string.
        metadata (dict[str, str]): Key-value annotations written at record time.
        completed_at (datetime): Timestamp of when the episode was completed.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    id_: str = Field(default_factory=lambda: str(uuid.uuid4()))
    task: Task
    rollout: str
    result: TaskResult | None = Field(default=None)
    error: Exception | str | None = Field(default=None)
    metadata: dict[str, str] = Field(default_factory=dict)
    completed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @staticmethod
    def _error_as_text(error: Exception | str | None) -> str | None:
        """
        Converts Exception instances to standard error strings. Pydantic cannot
        serialize Exception objects.

        Args:
            error (Exception | str | None): Error object to process.

        Returns:
            str | None: Serialized exception class name and message, or None.
        """
        if error is None or isinstance(error, str):
            return error
        return f"{type(error).__name__}: {error}"

    @field_serializer("error")
    def _serialize_error(self, error: Exception | str | None) -> str | None:
        """Serializes runtime error values cleanly for Pydantic exports."""
        return self._error_as_text(error)

    def format(
        self,
        mode: EpisodeFormatMode = EpisodeFormatMode.XML,
        exclude: set[str] | None = None,
        **kwargs,
    ) -> str:
        """
        Formats this episode sequence into a structured text stream.

        Args:
            mode (EpisodeFormatMode): Format mechanism to output.
            exclude (set[str] | None): Set of parameter keys to filter out.

        Returns:
            str: Formatted episode presentation text.
        """
        excluded = exclude if exclude is not None else {"id_", "rollout"}
        if mode == EpisodeFormatMode.CONCAT:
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
        excluded = exclude or set()
        lines = ["<episode>"]
        for field in Episode.model_fields:
            if field in excluded:
                continue
            val = getattr(self, field)
            if val is None:
                continue
            if field == "metadata":
                for key, v in val.items():
                    lines.append(f'  <metadata key="{escape(str(key))}">{escape(str(v))}</metadata>')
            elif field == "completed_at":
                ts = val.strftime("%Y-%m-%d %H:%M:%S")
                lines.append(f"  <completed_at>{ts}</completed_at>")
            elif field == "error":
                lines.append(f"  <error>{escape(self._error_as_text(val) or '')}</error>")
            else:
                lines.append(f"  <{field}>{escape(str(val))}</{field}>")
        lines.append("</episode>")
        return "\n".join(lines)

    def _format_concat(self, exclude: set[str] | None = None) -> str:
        """
        Renders the fields as space-separated inline tag blocks.

        Args:
            exclude (set[str] | None): Fields to ignore.

        Returns:
            str: Space-separated parameter summaries.
        """
        excluded = exclude or set()
        parts = []
        for field in Episode.model_fields:
            if field in excluded:
                continue
            val = getattr(self, field)
            if val is None:
                continue
            if field == "metadata":
                parts.extend(f"{key}={v}" for key, v in val.items())
            elif field == "completed_at":
                ts = val.strftime("%Y-%m-%d %H:%M:%S")
                parts.append(f"completed_at {ts}")
            elif field == "error":
                parts.append(f"error {self._error_as_text(val)}")
            else:
                parts.append(f"{field}: {val}")
        return " ".join(parts)

    def __str__(self) -> str:
        """Renders default string version of the episode using XML layout."""
        return self.format(EpisodeFormatMode.XML)