# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Project Does

RoboData is an LLM-powered knowledge graph explorer. Users ask natural language questions; the system navigates Wikidata (and optionally a local Neo4j graph) using a multi-stage reasoning loop, then returns answers with full provenance. It also supports batch evaluation against the LC-QuAD 2.0 benchmark.

## Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Single query
python -m backend.main -q "Who was Albert Einstein?"

# From config file
python -m backend.main -c experiment_configs/multi_stage_execution.yaml

# Interactive mode
python -m backend.main --interactive

# With optional features
python -m backend.main -q "..." --enable-metacognition --enable-question-decomposition

# Batch experiments
./run_experiments.sh

# Run tests
pytest backend/test/ -v
pytest backend/test/test_tools.py -v  # single file
python backend/test/run_tests.py       # full suite (makes real API calls)
```

Key CLI flags: `-o` (orchestrator type: `multi_stage`, `pee`, `codeact`, `hil`), `-d` (dataset path), `--benchmark` (compare pipelines), `--no-save` (skip writing results).

## Architecture

### Multi-Stage Orchestrator (primary entry point)

`backend/main.py` → `backend/utils.py` (factory) → `MultiStageOrchestrator`

The core loop in `backend/core/orchestrator/multi_stage/multi_stage_orchestrator.py` implements a **state machine** that iterates up to `max_turns` (default 30):

```
LocalExplorationState → RemoteExplorationState → GraphUpdateState → EvaluationState → FinishedState
```

Each state has its own `Toolbox` (defined in `toolboxes.py`) and `Prompts` (defined in `prompts.py`). The orchestrator calls the LLM agent, executes returned tool calls, detects redundancy/errors, and decides the next state. SPARQL/Cypher errors trigger a retry via a refinement LLM call.

### States (`backend/core/states/`)

- `standard_states.py` defines the five concrete states. Each implements `get_toolbox()` and `process()`.
- `StateContext` in `base_state.py` is the interface the orchestrator exposes to states.

### Agents (`backend/core/agents/`)

`BaseAgent` is abstract. `OpenAIAgent` (`openai.py`) is the primary implementation. Agents receive a list of messages and tool definitions (OpenAI function-calling format), return tool calls or text.

### Toolbox (`backend/core/toolbox/`)

`Tool` (abstract) → concrete tools in `wikidata/` and `graph/`. Each tool implements `execute()` and `get_definition()` (returns OpenAI-format JSON). `Toolbox` manages registration and execution with a configurable timeout.

Key tool groups:
- **Wikidata**: `SearchEntitiesTool`, `GetEntityInfoTool`, `SPARQLQueryTool`, `NeighborsExploration` — hit the live Wikidata API/SPARQL endpoint
- **Graph**: `CypherQueryTool`, `GetNodeTool`, `GetEdgeTool` — query/update the local Neo4j graph

### Knowledge Base (`backend/core/knowledge_base/`)

`KnowledgeGraph` wraps `Neo4jInterface`. Neo4j is **optional** — if not configured, local graph features are skipped. Configure via `default_config.yaml` or environment variables (`NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`).

### Memory (`backend/core/memory/`)

Two strategies (set in config): `SimpleMemory` (FIFO, max slots) and `SummaryMemory` (LLM-compresses old turns). The orchestrator also maintains per-`(tool_name, state_name)` execution history for redundancy detection.

### Metacognition (`backend/core/metacognition/`)

Optional module (`--enable-metacognition`). After each state, a separate LLM call assesses strategy and may inject guidance into the next prompt. Uses a dedicated `metacognition_model` (configurable separately from the main model).

## Configuration

Hierarchy (later overrides earlier):
1. `default_config.yaml` — system defaults
2. User YAML passed with `-c`
3. CLI flags

`backend/settings.py` contains all `Settings` dataclasses. Environment variables override YAML: `OPENAI_API_KEY`, `LLM_MODEL`, `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`.

Per-operation models can be set independently: `metacognition_model`, `evaluation_model`, `exploration_model`, `update_model`.

`evaluation_config.yaml` configures benchmark metrics (semantic similarity, entity IoU, triple F1).

## Adding New Components

- **New orchestrator**: Subclass `Orchestrator` in `backend/core/orchestrator/orchestrator.py`, register in `backend/utils.py` factory.
- **New state**: Implement `State` interface (`get_toolbox()`, `process()`), add to `standard_states.py`.
- **New tool**: Extend `Tool`, implement `execute()` + `get_definition()`, register in the relevant state's `Toolbox`.
- **New agent**: Subclass `BaseAgent`, implement `query_llm()`.

## Virtual Environment

A `.venv` exists at the repo root (Python 3.12). Activate with `source .venv/bin/activate`. A shared `.venv` is also used by the companion UI project at `/DATA/RoboData_UI`.
