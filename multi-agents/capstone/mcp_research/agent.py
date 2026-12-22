from __future__ import annotations

from pathlib import Path

from capstone.common.config import CapstoneConfig, build_llm, logger

# TODO: align exact class/factory names with src/framework/
from framework.agent.builder import AgentBuilder
from framework.memory.memory import Memory
from framework.memory_store.json import JsonMemoryStore
from framework.memory_store.qdrant.store import QdrantMemoryStore
from framework.tools.mcp.provider import MCPToolProvider

# Expected/drafted signatures (replace with actual from src/framework/):
# class MCPToolProvider:
#     def __init__(self, server_url: str, **kwargs): ...
#     def get_tools(self) -> list[BaseTool]: ...
#
# class JsonMemoryStore(BaseMemoryStore):
#     def __init__(self, file_path: Path | str): ...
#
# class QdrantMemoryStore(BaseMemoryStore):
#     def __init__(self, url: str, collection_name: str = "capstone_research"): ...
#
# class Memory:
#     def __init__(self, store: BaseMemoryStore, **kwargs): ...

SYSTEM_PROMPT = """You are a Research Assistant Agent with long-term memory and external MCP tools.
Follow this workflow:
1. Check memory for any prior findings relevant to the user's topic before searching.
2. Use the available MCP tools to gather new, authoritative information.
3. Synthesize findings clearly, citing sources and noting what came from prior memory vs. new lookups.
4. Save concise, structured takeaways back to memory for future sessions.
"""


def build_memory(cfg: CapstoneConfig, use_qdrant: bool = False):
    """Create a Memory instance backed by either Qdrant or local JSON."""
    if use_qdrant:
        logger.info("Initializing Qdrant memory store at %s", cfg.qdrant_url)
        # TODO: verify QdrantMemoryStore constructor args in src/framework/memory_store/qdrant/store.py
        store = QdrantMemoryStore(
            url=cfg.qdrant_url,
            collection_name="capstone_research",
        )
    else:
        cfg.memory_dir.mkdir(parents=True, exist_ok=True)
        store_path = Path(cfg.memory_dir) / "research_memory.json"
        logger.info("Initializing JSON memory store at %s", store_path)
        # TODO: verify JsonMemoryStore constructor args in src/framework/memory_store/json.py
        store = JsonMemoryStore(file_path=store_path)

    # TODO: verify Memory constructor / recipe helper in src/framework/memory/
    return Memory(store=store)


def create_mcp_research_agent(
    config: CapstoneConfig | None = None,
    use_qdrant: bool = False,
):
    """Build and return the MCP-connected Research Assistant agent."""
    cfg = config or CapstoneConfig()
    if not cfg.mcp_server_url:
        raise ValueError("MCP_SERVER_URL must be set in the environment or CapstoneConfig.")

    llm = build_llm(cfg)
    memory = build_memory(cfg, use_qdrant=use_qdrant)

    logger.info("Connecting to MCP server at %s", cfg.mcp_server_url)
    # TODO: verify MCPToolProvider initialization & tool loading in src/framework/tools/mcp/provider.py
    mcp_provider = MCPToolProvider(server_url=cfg.mcp_server_url)
    mcp_tools = mcp_provider.get_tools()

    # TODO: verify builder methods in src/framework/agent/builder.py
    agent = (
        AgentBuilder()
        .with_name("mcp_research_assistant")
        .with_llm(llm)
        .with_system_prompt(SYSTEM_PROMPT)
        .with_tools(mcp_tools)
        .with_memory(memory)
        .build()
    )
    return agent