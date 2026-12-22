"""Standard memory recipes for common episodic memory patterns."""

from pathlib import Path

from framework.base.llm import BaseLLM
from framework.data_structures.memory import Episode
from framework.memory.memory import Memory
from framework.memory_stores import JSONMemoryStore, QdrantMemoryStore

_REFLECTION_TEMPLATE = """\
You just completed the following task.

Task: {instruction}
Result: {result}

In one sentence, what is the key lesson or actionable insight from this \
experience that would help with similar tasks in the future?\
"""


def recency_memory(
    path: Path,
    max_results: int = 5,
) -> Memory:
    """Return a recency-based episodic memory backed by a JSONL directory."""
    return Memory(store=JSONMemoryStore(dir=path, max_results=max_results))


def similarity_memory(
    collection: str = "episodes",
    max_results: int = 5,
) -> Memory:
    """Return a similarity-based episodic memory backed by Qdrant."""
    return Memory(
        store=QdrantMemoryStore(
            collection_name=collection,
            max_results=max_results,
        ),
    )


def reflective_memory(
    llm: BaseLLM,
    collection: str = "episodes",
    max_results: int = 5,
    template: str | None = None,
) -> Memory:
    """Return a reflective episodic memory backed by Qdrant.

    If provided, `template` should include `{instruction}` and `{result}`
    placeholders.
    """
    reflection_template = template or _REFLECTION_TEMPLATE

    async def _reflect(episode: Episode) -> str:
        # An episode that ended in an error has no result; reflect on the
        # error instead.
        result = (
            episode.result.content
            if episode.result is not None
            else (
                "The task failed with an error: "
                f"{Episode._error_as_text(episode.error)}"
            )
        )
        prompt = reflection_template.format(
            instruction=episode.task.instruction,
            result=result,
        )
        completion = await llm.complete(prompt)
        return completion.response  # type: ignore[no-any-return]

    return Memory(
        store=QdrantMemoryStore(
            collection_name=collection,
            max_results=max_results,
        ),
        metadata_fns={"reflection": _reflect},
    )