---
title: "Implementation Plan: UI Hook Integration"
subtitle: "RoboData → RoboData_UI Agent Interface"
date: "2026-03-12"
titlepage: true
titlepage-color: "1e3a8a"
titlepage-text-color: "ffffff"
---

# Implementation Plan: UI Hook Integration

Three backward-compatible changes in dependency order to make RoboData pluggable into the RoboData_UI agent interface. All additions default to `None` / no-op, so existing CLI usage is unaffected.

---

## Step 1 — `backend/core/states/base_state.py` ✅ DONE (2026-03-14)

**Imports:** Add `Awaitable` to the existing `from typing import` line.

Add three concrete (non-abstract) members to `StateContext`, after the `remote_exploration_results` property:

1. `event_callback` property → returns `Optional[Callable[[dict], Awaitable[None]]]`, body is `return None`
2. `pre_commit_hook` property → returns `Optional[Callable[[dict], Awaitable[bool]]]`, body is `return None`
3. `notify_external_change(self, summary: str) -> None` method, body is `pass`

These must **not** be `@abstractmethod` — concrete defaults ensure existing subclasses are not broken.

---

## Step 2 — `backend/core/orchestrator/multi_stage/multi_stage_orchestrator.py` ✅ DONE (2026-03-14)

**Imports:** Add `Callable, Awaitable` to `from typing import`.

**`__init__`:** Add two optional params after `preparation_agent`:

```python
event_callback: Optional[Callable[[dict], Awaitable[None]]] = None,
pre_commit_hook: Optional[Callable[[dict], Awaitable[bool]]] = None,
```

Store as `self._event_callback` and `self._pre_commit_hook`.

**StateContext impl section:** Add property overrides for both hooks and implement `notify_external_change`:

```python
def notify_external_change(self, summary: str) -> None:
    notice = f"[EXTERNAL GRAPH CHANGE] {summary}"
    self.memory.add(notice, role="System")  # verify .add() vs .write()
    self._execution_history.append(notice)
```

**Main loop** — before the `try` block each iteration, emit `agent_state` event:

```python
if self._event_callback and self.current_state:
    await self._event_callback({
        "type": "agent_state",
        "state": self.current_state.name,
        "turn": self.current_turn,
    })
```

**End of `process_user_query`** — extract `final_graph` to a local variable (avoiding double `await`), then emit `session_complete` before `return`:

```python
final_graph = await self.knowledge_graph.get_whole_graph()
if self._event_callback:
    await self._event_callback({
        "type": "session_complete",
        "answer": self.final_answer or "No Answer generated.",
        "graph_snapshot": final_graph,
        "turns_taken": self.current_turn,
    })
return {"final_graph": final_graph, ...}
```

---

## Step 3 — `backend/core/states/standard_states.py` ✅ DONE (2026-03-14)

**Imports:** Add `import uuid`.

**Module level:** Add `_GRAPH_WRITE_TOOLS` dict mapping tool names to action strings — covering `fetch_node`, `fetch_relationship`, `fetch_reverse_relationship`, `remove_node`, `remove_edge` (confirm exact names against `toolboxes.py`):

```python
_GRAPH_WRITE_TOOLS = {
    "fetch_node": "add_node",
    "fetch_relationship": "add_edge",
    "fetch_reverse_relationship": "add_edge",
    "remove_node": "remove_node",
    "remove_edge": "remove_edge",
    "add_node": "add_node",
    "add_edge": "add_edge",
}
```

**`GraphUpdateState`:** Add two methods.

`_build_proposal` (static):

```python
@staticmethod
def _build_proposal(tool_name: str, args: dict, rationale: str = "") -> dict:
    action = _GRAPH_WRITE_TOOLS.get(tool_name, "add_node")
    return {
        "type": "graph_proposal",
        "proposal_id": str(uuid.uuid4()),
        "action": action,
        "payload": args,
        "rationale": rationale,
    }
```

`_guarded_execute` (async) — the core interception logic:

```python
async def _guarded_execute(
    self, context, tool_name, args, context_tag, rationale=""
) -> str:
    if tool_name not in _GRAPH_WRITE_TOOLS:
        return await context.execute_tool(tool_name, args, context_tag)

    proposal = self._build_proposal(tool_name, args, rationale)

    if context.event_callback:
        await context.event_callback(proposal)

    proceed = True
    if context.pre_commit_hook:
        proceed = await context.pre_commit_hook(proposal)

    if not proceed:
        return f"[SKIPPED by human: {proposal['proposal_id']}]"

    result = await context.execute_tool(tool_name, args, context_tag)

    if context.event_callback:
        await context.event_callback({
            "type": "graph_update",
            "action": proposal["action"],
            "payload": proposal["payload"],
        })
    return result
```

**Standard path** in `process()` — replace the single `await context.execute_tool_calls(response, "graph_update")` with an inline loop over `response.tool_calls`, calling `_guarded_execute` for each.

**Atomic path** — override `_execute_atomic_plan` on `GraphUpdateState` (copy from base `State`, replace the one `context.execute_tool(...)` call with `self._guarded_execute(...)`). This is the only way to intercept the atomic path without modifying the shared base method used by other states.

> **Implemented via alternative:** Added `_execute_single_tool()` hook to `State` base class in `base_state.py`. `_execute_atomic_plan` now calls `self._execute_single_tool(...)` instead of `context.execute_tool(...)` directly. `GraphUpdateState` overrides `_execute_single_tool` to call `_guarded_execute`. No copy of `_execute_atomic_plan` needed.

---

## Summary

| File | Change | Backward compatible |
|---|---|---|
| `states/base_state.py` | Add `event_callback`, `pre_commit_hook` properties and `notify_external_change()` to `StateContext` | Yes — defaults to `None` / no-op |
| `orchestrator/multi_stage/multi_stage_orchestrator.py` | Accept hooks in `__init__`; expose via `StateContext`; emit `agent_state` on transitions; emit `session_complete` at end | Yes — all params default to `None` |
| `states/standard_states.py` | Wrap graph writes in `GraphUpdateState` with proposal → gate → confirmation pattern | Yes — no hook = existing behaviour |

## What NOT to Change

Tools, memory, metacognition, agents, CLI entry point (`main.py`), settings, tests, any state other than `GraphUpdateState`.
