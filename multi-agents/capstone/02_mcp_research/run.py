from __future__ import annotations

import argparse

from capstone.02_mcp_research.agent import create_mcp_research_agent
from capstone.common.config import CapstoneConfig, logger


def run_research(
    query: str,
    mcp_server_url: str | None = None,
    use_qdrant: bool = False,
):
    """Run a research query using MCP tools and persistent memory."""
    base_cfg = CapstoneConfig()
    cfg = CapstoneConfig(
        model_name=base_cfg.model_name,
        temperature=base_cfg.temperature,
        memory_dir=base_cfg.memory_dir,
        qdrant_url=base_cfg.qdrant_url,
        mcp_server_url=mcp_server_url or base_cfg.mcp_server_url,
    )

    agent = create_mcp_research_agent(config=cfg, use_qdrant=use_qdrant)
    logger.info("Running research query: %s", query)

    # TODO: align invocation method (.run / .arun / .invoke) with src/framework/agent/llm_agent.py
    return agent.run(query)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the MCP Research Assistant capstone.")
    parser.add_argument("--query", required=True, help="Research question to investigate.")
    parser.add_argument(
        "--mcp-url",
        default=None,
        help="Override MCP_SERVER_URL from the environment.",
    )
    parser.add_argument(
        "--use-qdrant",
        action="store_true",
        help="Use Qdrant vector store instead of local JSON memory.",
    )
    args = parser.parse_args()

    result = run_research(
        query=args.query,
        mcp_server_url=args.mcp_url,
        use_qdrant=args.use_qdrant,
    )
    print("\n=== Research Findings ===")
    print(result)


if __name__ == "__main__":
    main()