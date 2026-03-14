from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any, Callable, Awaitable
from dataclasses import dataclass
import logging

# Define a generic context interface
class StateContext(ABC):
    """
    Interface for the context that States operate within.
    This decouples the States from the concrete Orchestrator implementation.
    """
    @property
    @abstractmethod
    def memory(self) -> Any: ...

    @property
    @abstractmethod
    def knowledge_graph(self) -> Any: ...

    @property
    @abstractmethod
    def llm_settings(self) -> Any: ...

    @abstractmethod
    def get_toolset(self, key: str) -> List[Dict]: ...
    
    @abstractmethod
    def log(self, message: str, level: int = logging.INFO, tag: str = "STATE"): ...

    @property
    @abstractmethod
    def active_plan(self) -> Optional[List[Dict]]: ...

    @active_plan.setter
    @abstractmethod
    def active_plan(self, value: Optional[List[Dict]]): ...

    @property
    @abstractmethod
    def execution_history(self) -> List[str]: ...

    @property
    @abstractmethod
    def local_exploration_results(self) -> List[Dict]: ...

    @property
    @abstractmethod
    def remote_exploration_results(self) -> List[Dict]: ...

    @property
    @abstractmethod
    def previous_state_name(self) -> str: ...

    @property
    def event_callback(self) -> Optional[Callable[[dict], Awaitable[None]]]:
        return None

    @property
    def pre_commit_hook(self) -> Optional[Callable[[dict], Awaitable[bool]]]:
        return None

    def notify_external_change(self, summary: str) -> None:
        pass

    @abstractmethod
    async def execute_tool(self, tool_name: str, arguments: Dict[str, Any], context_tag: str) -> str:
        """Execute a tool and return the result as a string."""
        ...

    @abstractmethod
    async def execute_tool_calls(self, llm_response: Any, context_tag: str) -> int:
        """Process and execute all tool calls in the LLM response."""
        ...

    @abstractmethod
    async def query_llm(self, messages: List[Dict], tools: Optional[List] = None, operation_type: str = None) -> Any:
        """Query the LLM provided by the context."""
        ...

class State(ABC):
    """
    Abstract base class for all Pipeline States.
    """
    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    async def process(self, context: StateContext, input_message: str) -> 'State':
        """
        Process the current turn based on context and input.
        Returns the NEXT state to transition to. 
        Return 'self' to stay in the current state.
        """
        pass

    @abstractmethod
    def get_toolbox(self, context: StateContext) -> Any:
        """
        Return the Toolbox associated with this state.
        Context can be used to inject dependencies into tools.
        """
        pass

    async def _execute_single_tool(
        self, context: StateContext, tool_name: str, refined_args: dict, phase: str
    ) -> str:
        """Execute one tool call during an atomic plan step. Override to intercept."""
        return await context.execute_tool(tool_name, refined_args, context_tag=phase)

    async def _execute_atomic_plan(self, context: StateContext, plan: List[Dict], phase: str) -> str:
        """
        Executes a list of planned steps using the Atomic Refiner -> Executor loop.
        Uses the shared context.active_plan for persistence.
        """
        # Import here to avoid circular dependencies
        from ..orchestrator.multi_stage.preparation_prompts import create_refiner_prompt
        import json
        
        # 0. Sync with blackboard
        if not context.active_plan or context.active_plan != plan:
            # New plan or taking ownership of provided plan
            context.active_plan = plan
            # Note: We don't reset execution_history here as it might contains results from previous plans
            # that we still want to keep as global context.
            
        MAX_RETRIES = 3
        results = []
        
        for i, task in enumerate(context.active_plan):
            # Check if this task was already completed in this plan instance
            if task.get("completed", False):
                results.append(f"Task: {task.get('intent')} (ALREADY COMPLETED)\nTool: {task.get('tool_name')}\nResult: {task.get('last_result', 'N/A')}")
                continue

            intent = task.get("intent")
            tool_name = task.get("tool_name") or task.get("tool")
            
            context.log(f"Atomic Task [{i+1}/{len(context.active_plan)}]: {intent} using {tool_name}", level=10)
            
            # Internal Retry Loop for the same task
            task_success = False
            for attempt in range(MAX_RETRIES):
                try:
                    context.log(f"  Attempt [{attempt+1}/{MAX_RETRIES}] for {tool_name}", level=10)
                    
                    # 1. Get Tool Schema
                    tools_in_phase = context.get_toolset(phase)
                    tool_schema = next((t for t in tools_in_phase if t['function']['name'] == tool_name), None)
                    
                    if not tool_schema:
                        context.log(f"Tool {tool_name} not found in {phase}", level=40, tag="ERROR")
                        break # Cannot retry missing tool
                        
                    # 2. Refine (Preparation Model)
                    global_memory = context.memory.read(max_characters=2000)
                    history_context = "GLOBAL EXECUTION HISTORY:\n" + "\n".join(context.execution_history)
                    history_context += "\n\nCURRENT PLAN PROGRESS:\n" + "\n".join(results)
                    
                    from ..orchestrator.multi_stage.preparation_prompts import create_refiner_prompt
                    refiner_prompt = create_refiner_prompt(intent, tool_schema, history=history_context)
                    
                    if " " in intent and tool_name in intent:
                        # HEURISTIC BYPASS: If intent looks like "tool_name arg1", parse it directly
                        try:
                            parts = intent.split(" ", 1)
                            if parts[0] == tool_name:
                                # Simple argument parsing heuristic
                                # This covers the "fetch_node Q123" case
                                heuristic_args = None
                                arg_str = parts[1].strip()
                                
                                # Check for common single-arg tools
                                if tool_name in ["fetch_node", "get_entity_info", "search_entities"]:
                                    # Try to guess the argument name from schema
                                    required_props = tool_schema['function']['parameters'].get('required', [])
                                    if len(required_props) == 1:
                                        heuristic_args = {required_props[0]: arg_str}
                                        # Default bools if missing
                                        if tool_name == "get_entity_info":
                                            heuristic_args["include_properties"] = True
                                        
                                if heuristic_args:
                                    context.log(f"    -> Bypassing refiner for clear intent: {intent}", level=10)
                                    refiner_response = type('obj', (object,), {'content': json.dumps(heuristic_args)})
                                else:
                                    # Fallback to LLM
                                    refiner_response = await context.query_llm(
                                        refiner_prompt.get_messages(), 
                                        tools=None, 
                                        operation_type="executor" 
                                    )
                            else:
                                 refiner_response = await context.query_llm(
                                    refiner_prompt.get_messages(), 
                                    tools=None, 
                                    operation_type="executor" 
                                )
                        except:
                             refiner_response = await context.query_llm(
                                refiner_prompt.get_messages(), 
                                tools=None, 
                                operation_type="executor" 
                            )
                    else:
                        refiner_response = await context.query_llm(
                            refiner_prompt.get_messages(), 
                            tools=None, 
                            operation_type="executor" 
                        )
                    
                    try:
                        # Robust JSON extraction
                        import re
                        content = refiner_response.content.strip()
                        json_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", content, re.DOTALL)
                        if json_match:
                            json_str = json_match.group(1)
                        else:
                            start = content.find('{')
                            end = content.rfind('}')
                            if start != -1 and end != -1:
                                json_str = content[start:end+1]
                            else:
                                json_str = content

                        refined_args = json.loads(json_str)
                    except Exception as parse_error:
                        context.log(f"    -> Failed to parse refined args (Attempt {attempt+1}): {parse_error}", level=30)
                        if attempt == MAX_RETRIES - 1:
                            raise parse_error
                        continue

                    context.log(f"    -> Refined Args: {refined_args}", level=10)
                    
                    # 3. Execute Tool
                    try:
                        result = await self._execute_single_tool(context, tool_name, refined_args, phase)
                        context.log(f"    -> Tool execution completed. Result length: {len(str(result))}", level=10)
                    except BaseException as tool_error:
                        context.log(f"    -> CRITICAL TOOL FAILURE in {tool_name} (Attempt {attempt+1}): {tool_error}", level=30)
                        if attempt == MAX_RETRIES - 1:
                            raise tool_error
                        continue

                    # Success!
                    str_result = str(result)
                    summary_result = str_result
                    if len(str_result) > 2000:
                        summary_result = str_result[:2000] + "... [TRUNCATED]"
                    
                    task_result_str = f"Task: {intent}\nTool: {tool_name}\nResult: {summary_result}"
                    results.append(task_result_str)
                    
                    # Update Blackboard
                    task["completed"] = True
                    task["last_result"] = summary_result
                    context.execution_history.append(task_result_str)
                    task_success = True
                    break # Exit retry loop
                    
                except Exception as e:
                    context.log(f"    -> Attempt {attempt+1} failed: {e}", level=30)
                    if attempt == MAX_RETRIES - 1:
                        results.append(f"Task: {intent} (FAILED AFTER {MAX_RETRIES} ATTEMPTS)\nError: {e}")
                    else:
                        # Small exponential backoff before retry
                        delay = 0.2 * (2 ** attempt)
                        await asyncio.sleep(delay)
            
            if not task_success:
                 context.log(f"Atomic Task failed after {MAX_RETRIES} attempts.", level=40, tag="ERROR")

        return "\n".join(results)
