from __future__ import annotations

import argparse

from capstone.03_subagent_workflow.agent import create_subagent_coordinator
from capstone.common.config import CapstoneConfig, logger


def run_workflow(task: str, config: CapstoneConfig | None = None):
    """Run a task through the hierarchical sub-agent coordinator."""
    coordinator = create_subagent_coordinator(config)
    logger.info("Starting sub-agent workflow for task: %s", task)

    # TODO: align invocation method (.run / .arun / .invoke) with src/framework/agent/llm_agent.py
    # Expected/drafted signature:
    # class LLMAgent:
    #     def run(self, prompt: str, **kwargs) -> str: ...
    return coordinator.run(task)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Hierarchical Sub-Agent Workflow capstone.")
    parser.add_argument(
        "--task",
        required=True,
        help="High-level goal for the coordinator to plan, implement, and review.",
    )
    args = parser.parse_args()

    result = run_workflow(args.task)
    print("\n=== Workflow Result ===")
    print(result)


if __name__ == "__main__":
    main()