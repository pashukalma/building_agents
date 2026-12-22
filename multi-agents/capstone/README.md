# Multi-Agents Capstones

Runnable Python modules (and future Jupyter notebooks) built on top of `src/framework/`.

## Structure
- `common/` — Shared LLM initialization, logging, and path/config helpers.
- `01_hitl_analyst/` — Human-in-the-Loop Data Analyst (`read_file`, `interpreter`, `human_input`).
- `02_mcp_research/` — MCP-connected Research Assistant with Qdrant/JSON memory.
- `03_subagent_workflow/` — Hierarchical coordinator delegating to local sub-agents.
- `04_a2a_orchestrator/` — Distributed multi-agent system over A2A.
- `notebooks/` — Interactive notebooks importing from the modules above.

## Running
From the `multi-agents/` root:
```bash
python -m capstone.01_hitl_analyst.run --file path/to/data.csv