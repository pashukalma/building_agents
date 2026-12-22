from __future__ import annotations

import argparse

from capstone.04_a2a_orchestrator.agent import create_a2a_orchestrator
from capstone.common.config import CapstoneConfig, logger


def run_a2a_orchestration(
    task: str,
    research_url: str | None = None,
    memory_url: str | None = None,
    streaming: bool = True,
    config: CapstoneConfig | None = None,
):
    """Run a task through the distributed A2A orchestrator."""
    orchestrator = create_a2a_orchestrator(
        config=config,
        research_agent_url=research_url,
        memory_agent_url=memory_url,
        streaming=streaming,
    )
    logger.info("Starting A2A orchestration for task: %s", task)

    # TODO: align invocation method (.run / .arun / .invoke) with src/framework/agent/llm_agent.py
    # Expected/drafted signature:
    # class LLMAgent:
    #     def run(self, prompt: str, **kwargs) -> str: ...
    return orchestrator.run(task)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Distributed A2A Orchestrator capstone.")
    parser.add_argument(
        "--task",
        required=True,
        help="Goal for the orchestrator to coordinate across remote A2A agents.",
    )
    parser.add_argument(
        "--research-url",
        default=None,
        help="Override A2A_RESEARCH_URL from the environment.",
    )
    parser.add_argument(
        "--memory-url",
        default=None,
        help="Override A2A_MEMORY_URL from the environment.",
    )
    parser.add_argument(
        "--no-stream",
        action="store_true",
        help="Use non-streaming A2A execution instead of streaming.",
    )
    args = parser.parse_args()

    result = run_a2a_orchestration(
        task=args.task,
        research_url=args.research_url,
        memory_url=args.memory_url,
        streaming=not args.no_stream,
    )
    print("\n=== A2A Orchestration Result ===")
    print(result)


if __name__ == "__main__":
    main()