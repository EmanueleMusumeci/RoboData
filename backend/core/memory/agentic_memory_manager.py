from typing import List, Dict, Any, Optional
import time
import json
from .memory import Memory

class AgenticMemoryManager:
    """
    Manages high-level memory context, including:
    - Pruning execution history to recover from errors.
    - Storing 'known failures' (anti-patterns) to avoid repetition.
    - Managing graph state snapshots (delegated to KnowledgeGraph).
    """

    def __init__(self, memory: Memory):
        self._memory = memory  # Underlying low-level memory (Simple/Summary)
        self.known_failures: List[Dict[str, Any]] = []
        self.snapshots: Dict[int, Any] = {} # turn_id -> snapshot_data

    @property
    def memory(self) -> Memory:
        """Access underlying memory directly if needed."""
        return self._memory

    def save_snapshot(self, turn_id: int, graph_snapshot: Any):
        """Save a snapshot of the graph state for a given turn."""
        self.snapshots[turn_id] = graph_snapshot

    def get_snapshot(self, turn_id: int) -> Optional[Any]:
        """Retrieve a snapshot for a given turn."""
        return self.snapshots.get(turn_id)

    def add_failure_rule(self, rule: str, context: Optional[Dict[str, Any]] = None):
        """
        Add a learned failure rule.
        Context can include entities, tool_names, or state info.
        """
        self.known_failures.append({
            "rule": rule,
            "context": context or {},
            "timestamp": time.time()
        })

    def get_known_failures_text(self) -> str:
        """Format known failures for prompt injection."""
        if not self.known_failures:
            return ""
        
        return "\n".join([f"- {f['rule']}" for f in self.known_failures])

    def prune_history(self, orchestrator: Any, failed_turns_count: int):
        """
        Prune the last N turns from the orchestrator's history and underlying memory.
        This "forgets" the immediate actions that led to failure, but keeps the
        high-level lesson (Failure Rule).
        """
        if failed_turns_count <= 0:
            return

        # 1. Prune Orchestrator Execution History (List[str] / List[dict])
        # Depending on implementation, might just be strings
        if hasattr(orchestrator, '_execution_history') and orchestrator._execution_history:
             # This list usually tracks tools/states per turn.
             # We need to be careful if it's strictly aligned with turn numbers.
             # For now, we slice the last items.
             orchestrator._execution_history = orchestrator._execution_history[:-failed_turns_count]

        # 2. Prune Tool Result Lists
        # These are used for context injection (e.g. remote_exploration_results)
        # We need to remove the last entries.
        # This is heuristics-based since results aren't strictly 1-per-turn.
        # A better way is to filter by 'turn' if recorded.
        
        current_turn = orchestrator.current_turn
        cutoff_turn = current_turn - failed_turns_count
        
        def prune_list(result_list):
            # Keep items where turn_id <= cutoff_turn
            # Assuming items have 'turn' key or we just strip last N if 1-to-1?
            # Orchestrator doesn't currently stamp 'turn' on all results in the list explicitly
            # but execute_tool does add it to 'contextual_tool_memory'.
            # Let's rely on contextual_tool_memory for accurate pruning if we use that.
            # But the 'results' lists are just flat lists.
            # SAFE FALLBACK: Just remove the last N items * number of tools per turn?
            # It's safer to clear the "active" recent list if we are rolling back to a previous state.
            pass

        # 3. Message Memory (The LLM context)
        # We need to ask the underlying memory to remove recent slots.
        # This depends on Memory implementation.
        if hasattr(self._memory, 'prune_last_n'):
            self._memory.prune_last_n(failed_turns_count) # Hypothetical method
        elif hasattr(self._memory, 'slots'):
             # Rudimentary pruning for SimpleMemory
             if len(self._memory.slots) > failed_turns_count:
                 self._memory.slots = self._memory.slots[:-failed_turns_count]
             else:
                 self._memory.slots = []
