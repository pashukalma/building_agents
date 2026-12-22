from __future__ import annotations

import argparse
from pathlib import Path

from capstone.01_hitl_analyst.agent import create_hitl_analyst
from capstone.common.config import CapstoneConfig, logger


def run_analysis(file_path: str | Path, task: str, config: CapstoneConfig | None = None):
    """Run the HITL Data Analyst on a target file."""
    target = Path(file_path).resolve()
    if not target.exists():
        raise FileNotFoundError(f"Dataset not found: {target}")

    agent = create_hitl_analyst(config)
    prompt = f"Dataset path: {target}\n\nTask: {task}"

    logger.info("Starting analysis on %s", target)
    # TODO: align invocation method (.run / .arun / .invoke) with src/framework/agent/llm_agent.py
    result = agent.run(prompt)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the HITL Data Analyst capstone.")
    parser.add_argument("--file", required=True, help="Path to the dataset file (CSV, JSON, etc.).")
    parser.add_argument(
        "--task",
        default="Inspect the dataset, summarize data quality issues, and propose next steps.",
        help="Analysis request for the agent.",
    )
    args = parser.parse_args()

    result = run_analysis(args.file, args.task)
    print("\n=== Final Result ===")
    print(result)


if __name__ == "__main__":
    main()