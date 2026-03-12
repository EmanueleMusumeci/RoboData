# Required Changes in `/DATA/RoboData`

These changes make RoboData pluggable into the RoboData_UI agent interface
(`backend/core/agent_interface.py`). All additions are **backward compatible** —
new parameters default to `None` and new methods have no-op defaults, so existing
CLI usage and tests are unaffected.

**All file paths below are relative to `/DATA/RoboData`.**

---

## 1. `backend/core/states/base_state.py` — `StateContext`

Add three optional hooks to the `StateContext` ABC.

### 1a. `event_callback` property

Async callable invoked with a serialised `AgentEvent` dict whenever a notable
event occurs (state transition, graph proposal, graph update, agent message).
States call it at the start of `process()` and around graph writes.

```python
from typing import Awaitable, Callable, Optional

@property
def event_callback(self) -> Optional[Callable[[dict], Awaitable[None]]]:
    """None = no streaming (default CLI behaviour)."""
    return None
```

Usage pattern inside states:
```python
if context.event_callback:
    await context.event_callback(event_dict)
```

### 1b. `pre_commit_hook` property

Async callable invoked with a serialised `GraphProposalEvent` dict **before**
each write to Neo4j. Returns `True` to proceed, `False` to skip the write.
`None` means auto-approve (existing behaviour).

```python
@property
def pre_commit_hook(self) -> Optional[Callable[[dict], Awaitable[bool]]]:
    """None = auto-approve all writes (default CLI behaviour)."""
    return None
```

### 1c. `notify_external_change` method

Called by the WebSocket layer when the user directly edits the graph from the
UI. Appends a notice to `memory` and `execution_history` so the agent picks up
the change at the next turn boundary without interrupting a running LLM call.

```python
def notify_external_change(self, summary: str) -> None:
    """
    Default: no-op. Override in the concrete orchestrator.

    Args:
        summary: e.g. "User added node Q42 (Douglas Adams)"
    """
    pass
```

---

## 2. `backend/core/orchestrator/multi_stage/multi_stage_orchestrator.py` — `MultiStageOrchestrator`

### 2a. Accept hook parameters in `__init__`

```python
def __init__(
    self,
    # ... existing params unchanged ...
    event_callback: Optional[Callable[[dict], Awaitable[None]]] = None,
    pre_commit_hook: Optional[Callable[[dict], Awaitable[bool]]] = None,
):
    ...
    self._event_callback = event_callback
    self._pre_commit_hook = pre_commit_hook
```

### 2b. Expose hooks through `StateContext`

```python
@property
def event_callback(self):
    return self._event_callback

@property
def pre_commit_hook(self):
    return self._pre_commit_hook
```

### 2c. Implement `notify_external_change`

```python
def notify_external_change(self, summary: str) -> None:
    notice = f"[EXTERNAL GRAPH CHANGE] {summary}"
    self.memory.write(notice)
    self.execution_history.append(notice)
```

### 2d. Emit `agent_state` event on every state transition

In the main loop, just before entering each new state:

```python
if self._event_callback and current_state:
    await self._event_callback({
        "type": "agent_state",
        "state": current_state.name,
        "turn": turn_count,
    })
```

### 2e. Emit `session_complete` at the end of `process_user_query()`

Add immediately before the existing `return result`:

```python
if self._event_callback:
    await self._event_callback({
        "type": "session_complete",
        "answer": result.get("answer", ""),
        "graph_snapshot": result.get("final_graph"),
        "turns_taken": result.get("turns_taken", 0),
    })
```

---

## 3. `backend/core/states/standard_states.py` — `GraphUpdateState`

Wrap every graph write call inside `process()` to emit a proposal event, gate
on human approval if a hook is set, then emit a confirmation on commit.

```python
import uuid

# Before each write tool call:
proposal = {
    "type": "graph_proposal",
    "proposal_id": str(uuid.uuid4()),
    "action": <"add_node" | "add_edge" | "remove_node" | "remove_edge">,
    "payload": <serialised node or edge dict>,
    "rationale": <intent string from the current plan step, or "">
}

if context.event_callback:
    await context.event_callback(proposal)

proceed = True
if context.pre_commit_hook:
    proceed = await context.pre_commit_hook(proposal)

if proceed:
    result = await context.execute_tool(tool_name, args, context_tag)  # unchanged

    if context.event_callback:
        await context.event_callback({
            "type": "graph_update",
            "action": proposal["action"],
            "payload": proposal["payload"],
        })
else:
    result = f"[SKIPPED by human: {proposal['proposal_id']}]"
```

The write tools themselves (`AddNodeTool`, `AddEdgeTool`, etc.) do **not** need
to change — interception happens in the state layer.

---

## Summary

| File | Change | Backward compatible |
|---|---|---|
| `states/base_state.py` | Add `event_callback`, `pre_commit_hook` properties and `notify_external_change()` to `StateContext` | Yes — defaults to `None` / no-op |
| `orchestrator/multi_stage/multi_stage_orchestrator.py` | Accept hooks in `__init__`; expose via `StateContext`; emit `agent_state` on transitions; emit `session_complete` at end | Yes — all params default to `None` |
| `states/standard_states.py` | Wrap graph writes in `GraphUpdateState` with proposal → gate → confirmation pattern | Yes — no hook = existing behaviour |

No changes required to: tools, memory, metacognition, agents, CLI entry point, settings, or tests.
