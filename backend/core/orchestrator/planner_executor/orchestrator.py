import logging
import time
from typing import Dict, Any, List, Optional, Tuple
from .base import PEEContext, Planner, Executor, Evaluator, SubGoal
from .planner import DefaultPlanner
from .executor import AtomicExecutor
from .evaluator import DefaultEvaluator

class PEEOrchestrator(PEEContext):
    """
    The main orchestrator implementing the Planner-Executor-Evaluator (PEE) pattern.
    """
    
    def __init__(
        self,
        agent: Any,
        knowledge_graph: Any,
        memory: Any,
        llm_settings: Any,
        planner: Optional[Planner] = None,
        executor: Optional[Executor] = None,
        evaluator: Optional[Evaluator] = None,
        max_turns: int = 10
    ):
        self._agent = agent
        self._knowledge_graph = knowledge_graph
        self._memory = memory
        self._llm_settings = llm_settings
        self._blackboard = {}
        
        self.planner = planner or DefaultPlanner()
        self.executor = executor or AtomicExecutor()
        self.evaluator = evaluator or DefaultEvaluator()
        
        self.max_turns = max_turns
        self.current_turn = 0
        self.start_time = None
        
        # Performance stats
        self.statistics = {
            "start_time": None,
            "end_time": None,
            "turns": 0,
            "subgoals_total": 0,
            "subgoals_completed": 0,
            "cost": 0.0
        }

    # --- PEEContext Implementation ---
    
    @property
    def memory(self) -> Any: return self._memory
    
    @property
    def knowledge_graph(self) -> Any: return self._knowledge_graph
    
    @property
    def llm_settings(self) -> Any: return self._llm_settings
    
    @property
    def blackboard(self) -> Dict[str, Any]: return self._blackboard
    
    def get_toolset(self, phase: str) -> List[Dict]:
        """Delegate toolset retrieval to a utility or local registry."""
        # This will need to be linked to the toolboxes created in utils.py
        # For now, we assume the agent or a global registry can provide them.
        # In the real implementation, we'll pass toolboxes to the constructor.
        if hasattr(self, '_toolsets'):
            return self._toolsets.get(phase, [])
        return []

    def set_toolsets(self, toolsets: Dict[str, List[Dict]]):
        self._toolsets = toolsets

    def log(self, message: str, level: int = logging.INFO, tag: str = "PEE"):
        logging.log(level, f"[{tag}] {message}")

    async def query_llm(self, messages: List[Dict], tools: Optional[List] = None, operation_type: str = None) -> Any:
        return await self._agent.query_llm(messages, tools=tools, operation_type=operation_type)

    async def execute_tool(self, tool_name: str, arguments: Dict[str, Any], context_tag: str) -> str:
        # Unpack arguments for the agent/toolbox which expects **kwargs
        return await self._agent.execute_tool(tool_name, **arguments)

    # --- Orchestration Loop ---

    async def process_user_query(self, query: str) -> Dict[str, Any]:
        """Main loop: Plan -> Execute -> Evaluate."""
        self.start_time = time.time()
        self.statistics["start_time"] = self.start_time
        self._blackboard["query"] = query
        self.current_turn = 0
        
        self.log(f"Starting PEE Loop for query: {query}")
        self.memory.add(f"User Query: {query}", role="User")
        
        while self.current_turn < self.max_turns:
            self.current_turn += 1
            self.statistics["turns"] = self.current_turn
            self.log(f"--- TURN {self.current_turn} ---")
            
            # 1. PLAN
            current_plan = await self.planner.plan(self)
            self.statistics["subgoals_total"] += len(current_plan)
            
            # 2. EXECUTE
            executed_goals = await self.executor.execute(self, current_plan)
            for g in executed_goals:
                if g.status == "completed":
                    self.statistics["subgoals_completed"] += 1
            
            # 3. EVALUATE
            evaluation = await self.evaluator.evaluate(self)
            
            if evaluation["status"] == "complete":
                self.log(f"Goal achieved: {evaluation['reason']}")
                return self._format_result("Finished", evaluation["answer"])
                
            if evaluation["status"] == "fail":
                self.log(f"Goal failed: {evaluation['reason']}", level=40)
                return self._format_result("Failed", evaluation["answer"])
                
            self.log(f"Continuing: {evaluation['reason']}")
            # Continue to next turn (New Plan created based on updated memory/graph)
            
        return self._format_result("Max Turns Reached", "I ran out of turns to find the answer.")

    def _format_result(self, status: str, answer: str) -> Dict[str, Any]:
        self.statistics["end_time"] = time.time()
        duration = self.statistics["end_time"] - self.statistics["start_time"]
        
        return {
            "status": status,
            "answer": answer,
            "turns_taken": self.current_turn,
            "max_turns": self.max_turns,
            "attempts": {
                "remote_explorations": self.statistics.get("subgoals_completed", 0),
                "local_explorations": 0,
                "failures": []
            },
            "metadata": {
                "turns": self.current_turn,
                "duration_seconds": duration,
                "statistics": self.statistics
            }
        }

