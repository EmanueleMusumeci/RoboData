import time
from typing import Dict, Any, List, Optional
from .base_state import State, StateContext
from .standard_states import RemoteExplorationState

class FailureRecoveryState(State):
    """
    Critical state for recovering from planning failures.
    Triggered when EvaluationState detects a contradiction or invalid plan.
    
    Responsibilities:
    1. Reflect on the failure specific reasoning.
    2. Generate a 'Failure Rule' to avoid repetition.
    3. Prune execution history (short-term memory).
    4. Rollback graph state (if applicable).
    5. Transition back to Planning (RemoteExploration) with new constraints.
    """
    
    def __init__(self, reasoning: str, failed_turn_count: int = 2):
        super().__init__("FAILURE_RECOVERY")
        self.reasoning = reasoning
        self.failed_turn_count = failed_turn_count
        self._toolbox = None

    def get_toolbox(self, context: StateContext) -> Any:
        if self._toolbox: return self._toolbox
        from ..toolbox.toolbox import Toolbox
        self._toolbox = Toolbox() # No external tools needed, just internal logic + LLM
        return self._toolbox

    async def process(self, context: StateContext, input_message: str) -> State:
        context.log(f"Starting Failure Recovery. Reason: {self.reasoning}", level=30, tag="RECOVERY")
        
        # 1. Reflection: Formulate a Failure Rule
        # We ask an LLM to turn the specific reasoning into a generalizable rule
        rule = await self._formulate_rule(context, self.reasoning)
        context.log(f"Learned Failure Rule: {rule}", level=30, tag="LEARNING")
        
        # 2. Update Agentic Memory
        if hasattr(context, 'memory_manager'):
             context.memory_manager.add_failure_rule(
                 rule, 
                 context={
                     "reasoning": self.reasoning,
                     "failed_state": "EVAL_REMOTE_DATA", # Assumption
                     "turn": context.current_turn
                 }
             )
        
        # 3. Prune History
        # We remove the last N steps that led to this failure
        if hasattr(context, 'memory_manager'):
            context.log(f"Pruning last {self.failed_turn_count} turns from history...", level=20)
            context.memory_manager.prune_history(context, self.failed_turn_count)
            
        # 4. Rollback Graph
        # We restore the snapshot from before the failed turns
        target_turn = context.current_turn - self.failed_turn_count
        # Ensure we don't go below 0 or invalid turns
        if target_turn < 0: target_turn = 0
            
        if hasattr(context, 'memory_manager'):
            snapshot = context.memory_manager.get_snapshot(target_turn)
            if snapshot:
                context.log(f"Rolling back graph to state at turn {target_turn}...", level=20)
                # Restore snapshot
                # Note: context.knowledge_graph is the high-level wrapper
                # We need to call the method we just added
                await context.knowledge_graph.restore_snapshot(snapshot)
            else:
                context.log(f"No snapshot found for turn {target_turn}, skipping graph rollback.", level=20)

        # 5. Transition
        # Return to Planning (RemoteExploration)
        # The Orchestrator will pick up the new 'known_failures' from memory_manager in the next prompt
        return RemoteExplorationState()

    async def _formulate_rule(self, context: StateContext, reasoning: str) -> str:
        """
        Uses an LLM to distill the detailed reasoning into a concise instruction/rule.
        """
        # Simple one-shot prompt
        messages = [
            {"role": "system", "content": "You are a metacognitive module. Your goal is to formulate a concise 'Failure Rule' based on an error analysis."},
            {"role": "user", "content": f"""
            Error Analysis: "{reasoning}"
            
            Task: Create a single, concise rule that the Planner can follow to avoid this mistake in the future.
            Format: Imperative sentence. Be specific about entities or IDs.
            Example: "Do NOT query entity Q123 for 'Director'. Use Q456 instead."
            
            Rule:
            """}
        ]
        
        # We use the default model for this lightweight task
        response = await context.query_llm(messages, operation_type="reflection")
        return response.content.strip()
