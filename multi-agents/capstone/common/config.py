### 2. `capstone/common/config.py`
Centralizes project paths, environment loading, and LLM creation so both `.py` scripts and notebooks can reuse it.

```python
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from framework.logger import get_logger  # TODO: verify logger export name in src/framework/logger.py

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CAPSTONE_ROOT = PROJECT_ROOT / "capstone"
DATA_DIR = CAPSTONE_ROOT / "data"

logger = get_logger("capstone")


@dataclass(frozen=True)
class CapstoneConfig:
    """Shared runtime settings for all capstone workflows."""

    model_name: str = os.getenv("LLM_MODEL", "gpt-4o-mini")
    temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.0"))
    memory_dir: Path = PROJECT_ROOT / ".capstone_memory"
    qdrant_url: str = os.getenv("QDRANT_URL", "http://localhost:6333")
    mcp_server_url: str = os.getenv("MCP_SERVER_URL", "")


def build_llm(config: CapstoneConfig | None = None):
    """Instantiate the framework LLM wrapper.

    # TODO: align class name and constructor args with src/framework/llms/llm.py.
    """
    cfg = config or CapstoneConfig()
    from framework.llms.llm import LLM

    # Expected/drafted signature (replace with actual from src/framework/llms/llm.py):
    # class LLM(BaseLLM):
    #     def __init__(self, model: str, temperature: float = 0.0, **kwargs): ...
    return LLM(model=cfg.model_name, temperature=cfg.temperature)