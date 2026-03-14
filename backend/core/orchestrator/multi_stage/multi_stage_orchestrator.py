
import asyncio
import time
import traceback
import json
from typing import Any, List, Dict, Optional, Callable, Awaitable, TYPE_CHECKING
from enum import Enum
from ...utils.throttling import GlobalThrottler

# Global LLM throttler
llm_throttler = GlobalThrottler.get("llm", min_delay=0.1)

if TYPE_CHECKING:
    from ...metacognition.metacognition import Metacognition

from ..orchestrator import Orchestrator
from ...memory import Memory, SimpleMemory, SummaryMemory
from ...agents.agent import Query
from ...toolbox.toolbox import Toolbox
from ...knowledge_base.graph import KnowledgeGraph
from ...logging import setup_logger, log_debug, log_turn_separator, log_prompt, log_response

# Import the new State Architecture
from ...states.base_state import State, StateContext
from ...states.standard_states import (
    LocalExplorationState, 
    RemoteExplorationState, 
    GraphUpdateState, 
    EvaluationState,
    FinishedState
)
from .statistics import create_statistics_collector
from .statistics import create_statistics_collector
from .preparation_prompts import create_hierarchical_preparation_prompt # Legacy optimization support
from ...memory.agentic_memory_manager import AgenticMemoryManager

class MultiStageOrchestrator(Orchestrator, StateContext):
    """
    Refactored Multi-Stage Orchestrator using the State Pattern.
    Acts as the 'Context' for the standard states.
    """
    
    def __init__(self, 
                 agent: Any, 
                 knowledge_graph: KnowledgeGraph,
                 memory: Optional[Memory] = None, 
                 context_length: int = 128000,
                 local_exploration_toolbox: Optional[Toolbox] = None,
                 remote_exploration_toolbox: Optional[Toolbox] = None,
                 graph_update_toolbox: Optional[Toolbox] = None,
                 evaluation_toolbox: Optional[Toolbox] = None,
                 use_summary_memory: bool = True,
                 memory_max_slots: int = 20,
                 max_turns: int = 10,
                 experiment_id: Optional[str] = None,
                 enable_question_decomposition: bool = False,
                 metacognition: Optional['Metacognition'] = None,
                 llm_settings: Optional[Any] = None,
                 include_tools_text: bool = True,
                 use_concise_tools: bool = False,
                 preparation_agent: Optional[Any] = None,
                 event_callback: Optional[Callable[[dict], Awaitable[None]]] = None,
                 pre_commit_hook: Optional[Callable[[dict], Awaitable[bool]]] = None):
        
        # Logging setup
        if experiment_id is None:
            from datetime import datetime
            experiment_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.experiment_id = experiment_id
        
        # Ensure logger is set up with correct experiment_id
        setup_logger(experiment_id=experiment_id)

        # Memory setup
        if memory is None:
            if use_summary_memory:
                memory = SummaryMemory(max_slots=memory_max_slots, agent=agent)
            else:
                memory = SimpleMemory(max_slots=memory_max_slots)
                
        super().__init__(agent, memory, metacognition)
        
        # Agentic Memory Manager wrapper
        self.memory_manager = AgenticMemoryManager(self.memory)
        
        self._knowledge_graph = knowledge_graph
        self._llm_settings = llm_settings
        self.max_turns = max_turns
        self.current_turn = 0
        self.current_query = None
        self.statistics = None
        self._previous_state_name = "Initial"
        
        # Config
        self.include_tools_text = include_tools_text
        self.use_concise_tools = use_concise_tools
        self.preparation_agent = preparation_agent
        self._event_callback = event_callback
        self._pre_commit_hook = pre_commit_hook
        self.enable_question_decomposition = enable_question_decomposition
        
        # Store toolboxes in context
        self.local_exploration_toolbox = local_exploration_toolbox
        self.remote_exploration_toolbox = remote_exploration_toolbox
        self.graph_update_toolbox = graph_update_toolbox
        self.evaluation_toolbox = evaluation_toolbox
        
        # State Machine
        self.current_state: State = None
        
        # Result tracking (exposed for final answer generation)
        self.tool_call_results = []
        self._remote_exploration_results = []
        self._local_exploration_results = []
        self.final_answer = None
        self.original_query = None 
        
        # Contextual memory: track tool executions by [tool_name, state] for targeted context
        # Key: (tool_name, state_name), Value: list of execution results
        self.contextual_tool_memory = {}
        
        # Blackboard for plan persistence
        self._active_plan: Optional[List[Dict]] = None
        self._execution_history: List[str] = []
        
    async def start(self):
        """Satisfy abstract method requirement. Main entry point is process_user_query."""
        pass

    # --- StateContext Implementation ---
    @property
    def memory(self) -> Memory:
        return self._memory 
        
    @memory.setter
    def memory(self, value):
        self._memory = value

    @property
    def knowledge_graph(self) -> KnowledgeGraph:
        return self._knowledge_graph

    @property
    def llm_settings(self) -> Any:
        return self._llm_settings

    def get_toolset(self, key: str) -> List[Dict]:
        """
        Deprecated: States should manage their own tools via get_toolbox.
        This remains for backward compatibility or if specific key lookup is needed
        via State inspection.
        """
        if self.current_state:
             toolbox = self.current_state.get_toolbox(self)
             return toolbox.get_openai_tools(concise=self.use_concise_tools) if toolbox else []
        return []

    @property
    def active_plan(self) -> Optional[List[Dict]]:
        return self._active_plan
        
    @active_plan.setter
    def active_plan(self, value: Optional[List[Dict]]):
        self._active_plan = value

    @property
    def execution_history(self) -> List[str]:
        return self._execution_history
        
    @property
    def local_exploration_results(self) -> List[Dict]:
        return self._local_exploration_results

    @property
    def remote_exploration_results(self) -> List[Dict]:
        return self._remote_exploration_results

    @property
    def previous_state_name(self) -> str:
        return self._previous_state_name

    @property
    def event_callback(self) -> Optional[Callable[[dict], Awaitable[None]]]:
        return self._event_callback

    @property
    def pre_commit_hook(self) -> Optional[Callable[[dict], Awaitable[bool]]]:
        return self._pre_commit_hook

    def notify_external_change(self, summary: str) -> None:
        notice = f"[EXTERNAL GRAPH CHANGE] {summary}"
        self.memory.add(notice, role="System")
        self._execution_history.append(notice)

    def log(self, message: str, level: int = 20, tag: str = "STATE"):
        log_debug(message, tag)

    async def execute_tool(self, tool_name: str, arguments: Dict[str, Any], context_tag: str) -> str:
        """Execute a single tool using the current state's toolbox with full tracking, contextual memory, and retry logic."""
        if not self.current_state:
            return "Error: No active state to execute tool."

        # REDUNDANCY CHECK: Skip if exact same call was made successfully in this turn or state
        # (This addresses the "repeated forever" issue noted by user)
        # We check both current_state and execution history for identical calls
        state_name = self.current_state.name if self.current_state else "unknown"
        
        for previous_call in self.tool_call_results:
            if (previous_call.get("tool_name") == tool_name and 
                previous_call.get("arguments") == arguments and 
                previous_call.get("state") == state_name and 
                "result" in previous_call): # Don't skip if it failed
                
                self.log(f"Skipping redundant call to {tool_name} with same arguments in state {state_name}", level=20)
                return previous_call["result"]

        # Start timing
        start_time = time.time()
        
        toolbox = self.current_state.get_toolbox(self)
        if not toolbox:
            return f"Error: No toolbox available in state {self.current_state.name}."

        # RETRY LOGIC FOR QUERY TOOLS
        retriable_tools = ["sparql_query", "cypher_query", "run_cypher", "wikidata_query"]
        max_retries = 3
        attempt = 0
        current_args = arguments

        while attempt <= max_retries:
            attempt += 1
            try:
                # Get tool object (needed for format_result)
                tool = toolbox.get_tool(tool_name)
                if not tool:
                    raise ValueError(f"Tool '{tool_name}' not found in {state_name} toolbox.")
                
                # Execute the tool
                result = await tool.execute(**current_args)
                
                # Check for logic/syntax errors in result
                is_error = False
                error_msg = ""
                
                # Check dictionary results (common for SPARQL tool)
                if isinstance(result, dict) and not result.get("success", True):
                     is_error = True
                     error_msg = result.get("error", "Unknown error")
                # Check string results (common for some tools returning error strings)
                elif isinstance(result, str) and (result.startswith("Error:") or "Syntax error" in result or "syntax error" in result):
                     is_error = True
                     error_msg = result
                     
                # RETRY CONDITION
                if is_error and tool_name in retriable_tools and attempt <= max_retries:
                    self.log(f"Tool {tool_name} failed (Attempt {attempt}/{max_retries}): {error_msg}. Retrying with refinement...", level=30)
                    new_args = await self._refine_tool_args(tool_name, current_args, error_msg)
                    if new_args:
                        current_args = new_args
                        continue # Retry loop
                    else:
                        self.log("Refinement failed, falling through to return error.", level=30)
                        # Fall through to return the error result logic below

                # --- SUCCESS PATH (or final failure) ---
                
                # Format the result (CRITICAL: prevents memory bloat)
                formatted_result = tool.format_result(result)
                
                # Log the result
                from ...logging import log_tool_result
                log_tool_result(tool_name, current_args, formatted_result, context_tag)
                
                # Record in statistics
                if self.statistics:
                    self.statistics.record_tool_execution(
                        tool_name, current_args, start_time, formatted_result,
                        context_tag, success=True
                    )
                
                # Add to contextual memory (tool+state specific)
                context_key = (tool_name, state_name)
                if context_key not in self.contextual_tool_memory:
                    self.contextual_tool_memory[context_key] = []
                self.contextual_tool_memory[context_key].append({
                    "arguments": current_args,
                    "result": formatted_result,
                    "turn": self.current_turn,
                    "timestamp": time.time()
                })
                
                # Build memory message with contextual history
                context_history = self._get_contextual_tool_history(tool_name, state_name)
                memory_msg = f"Tool {tool_name} executed with arguments {current_args}. Result: {formatted_result}"
                if context_history:
                    memory_msg += f"\n[Previous {tool_name} executions in {state_name}: {context_history}]"
                
                self.memory.add(memory_msg, role="System")
                
                # Store in structured format with context field
                tool_result_entry = {
                    "tool_name": tool_name,
                    "arguments": current_args,
                    "result": formatted_result,
                    "context": context_tag,
                    "state": state_name
                }
                self.tool_call_results.append(tool_result_entry)
                
                # Add to context-specific result lists (use dict, not string)
                if "remote" in context_tag:
                    self.remote_exploration_results.append(tool_result_entry)
                elif "local" in context_tag:
                    self.local_exploration_results.append(tool_result_entry)
                
                return formatted_result
                
            except Exception as e:
                # EXCEPTION HANDLER
                traceback.print_exc()
                error_message = f"Error: {str(e)}"
                
                # Retry on exception for retriable tools
                if tool_name in retriable_tools and attempt <= max_retries:
                    self.log(f"Tool {tool_name} raised exception (Attempt {attempt}/{max_retries}): {e}. Retrying with refinement...", level=30)
                    new_args = await self._refine_tool_args(tool_name, current_args, str(e))
                    if new_args:
                        current_args = new_args
                        continue # Retry loop
                
                # Final failure log
                from ...logging import log_tool_error
                log_tool_error(tool_name, current_args, error_message, context_tag)
                
                # Record failed execution in statistics
                if self.statistics:
                    self.statistics.record_tool_execution(
                        tool_name, current_args, start_time, error_message,
                        context_tag, success=False, error_message=error_message
                    )
                
                # Add error to contextual memory
                context_key = (tool_name, state_name)
                if context_key not in self.contextual_tool_memory:
                    self.contextual_tool_memory[context_key] = []
                self.contextual_tool_memory[context_key].append({
                    "arguments": current_args,
                    "error": error_message,
                    "turn": self.current_turn,
                    "timestamp": time.time()
                })
                
                # Add error to memory with context
                self.memory.add(
                    f"Tool {tool_name} failed with arguments {current_args}: {error_message}",
                    role="System"
                )
                
                # Store error in structured format
                tool_error_entry = {
                    "tool_name": tool_name,
                    "arguments": current_args,
                    "error": error_message,
                    "context": context_tag,
                    "state": state_name
                }
                self.tool_call_results.append(tool_error_entry)
                
                # Add errors to context-specific lists
                if "remote" in context_tag:
                    self.remote_exploration_results.append(tool_error_entry)
                elif "local" in context_tag:
                    self.local_exploration_results.append(tool_error_entry)
                
                return error_message

    async def _refine_tool_args(self, tool_name: str, arguments: Dict[str, Any], error: str) -> Optional[Dict[str, Any]]:
        """Refine tool arguments using LLM to fix syntax errors."""
        prompt = [
            {"role": "system", "content": "You are an expert at fixing syntax errors in database queries (SPARQL, Cypher). Return ONLY valid JSON."},
            {"role": "user", "content": f"The tool '{tool_name}' failed with this error:\n{error}\n\nThe arguments were:\n{json.dumps(arguments, indent=2)}\n\nPlease provide corrected arguments as a valid JSON object. Do not explain, just return JSON."}
        ]
        
        try:
            response = await self.query_llm(prompt, operation_type="refinement")
            content = response.content.strip()
            # formatting
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0].strip()
            elif "```" in content:
                content = content.split("```")[1].strip()
            
            return json.loads(content)
        except Exception as e:
            self.log(f"Argument refinement failed: {e}", level=40)
            return None
    
    def _get_contextual_tool_history(self, tool_name: str, state_name: str, max_entries: int = 3) -> str:
        """Get a summary of previous executions of this tool in this state."""
        context_key = (tool_name, state_name)
        if context_key not in self.contextual_tool_memory:
            return ""
        
        history = self.contextual_tool_memory[context_key]
        if len(history) <= 1:  # Current execution not yet added or only current
            return ""
        
        # Show last N executions (excluding current, which is last)
        recent = history[-(max_entries+1):-1]  # Get previous N, not including current
        if not recent:
            return ""
        
        summaries = []
        for i, exec_info in enumerate(recent, 1):
            if "error" in exec_info:
                summaries.append(f"#{i} FAILED: {exec_info['error'][:50]}")
            else:
                result_preview = exec_info['result'][:80] if len(exec_info['result']) > 80 else exec_info['result']
                summaries.append(f"#{i} OK: {result_preview}")
        
        return "; ".join(summaries)

    async def execute_tool_calls(self, llm_response: Any, context_tag: str) -> int:
        """Execute all tool calls in the LLM response."""
        if not llm_response.tool_calls:
            return 0
            
        count = 0
        for tool_call in llm_response.tool_calls:
            if isinstance(tool_call, dict):
                tool_name = tool_call.get("function", {}).get("name")
                args_str = tool_call.get("function", {}).get("arguments", "{}")
            else:
                tool_name = tool_call.function.name
                args_str = tool_call.function.arguments

            try:
                args = json.loads(args_str)
                # execute_tool now handles ALL logging, memory, statistics, and tracking
                await self.execute_tool(tool_name, args, context_tag)
                count += 1
            except Exception as e:
                log_debug(f"Failed to parse tool arguments for {tool_name}: {e}", "ERROR")
                
        return count

    async def query_llm(self, messages: List[Dict], tools: Optional[List] = None, operation_type: str = None, model: str = None, **kwargs) -> Any:
        """
        Query the LLM, potentially using the Hierarchical Optimization (Prep -> Exec).
        """
        # If explicitly asking for 'planner' or 'preparation', route to appropriate agent
        if operation_type in ["planner", "preparation"]:
            # If model is provided, use it. Otherwise, look up default for operation.
            model = model or (self.llm_settings.get_model_for_operation(operation_type) if self.llm_settings else None)
            
            # Prepare logging
            log_debug(f"Querying {operation_type} model: {model}", "QUERY")
            
            # Route to preparation_agent if available for preparation operations
            if operation_type == "preparation" and self.preparation_agent:
                # Log prompt for preparation agent
                try:
                    system_msg = ""
                    user_msg = ""
                    assistant_msg = ""
                    for msg in messages:
                        role = msg.get('role') if isinstance(msg, dict) else getattr(msg, 'role', '')
                        content = msg.get('content') if isinstance(msg, dict) else getattr(msg, 'content', '')
                        if role == 'system': system_msg += str(content) + "\n"
                        elif role == 'user': user_msg += str(content) + "\n"
                        elif role == 'assistant': assistant_msg += str(content) + "\n"
                    
                    log_prompt(
                        system=system_msg,
                        user=user_msg,
                        assistant=assistant_msg,
                        context="PREPARATION",
                        available_tools=tools
                    )
                except Exception as log_err:
                    log_debug(f"Failed to log preparation prompt: {log_err}", "WARNING")

                await llm_throttler.throttle()
                # Prep agent might not accept 'model' arg if it's fixed, but we'll try passing kwargs if it supports it
                # For now, assume prep agent is fixed model unless we enhance Agent interface
                prep_response = await self.preparation_agent.query_llm(messages, tools, **kwargs)
                
                # Log response
                try:
                    log_response(prep_response.content, context="PREPARATION")
                except:
                    pass
                    
                return prep_response
            
            # Otherwise use main agent with specific model
            await llm_throttler.throttle()
            return await self._query_llm_with_timing(messages, tools, operation_type=operation_type, model=model, **kwargs)
            
        # Standard 'exploration' or 'evaluation' might trigger the legacy Hierarchical Prep step
        # IF atomic_execution is FALSE (otherwise State handles it)
        # AND we have a preparation agent/model configured.
        
        # Identify if we should use legacy hierarchical prep
        should_use_prep = (
            self.preparation_agent is not None 
            and operation_type == "exploration"
            and not getattr(self.llm_settings, 'use_atomic_execution', False)
        )
        
        if should_use_prep:
            return await self._query_llm_hierarchical(operation_type, messages, tools)
            
        await llm_throttler.throttle()
        return await self._query_llm_with_timing(messages, tools, operation_type=operation_type, model=model, **kwargs)

    # --- Internal Helpers ---

    async def _query_llm_with_timing(self, messages: List[Dict], tools=None, operation_type=None, model=None, **kwargs):
        """Query LLM and track timing."""
        
        # Log the prompt if we have message structure
        try:
            system_msg = ""
            user_msg = ""
            assistant_msg = ""
            
            for msg in messages:
                role = msg.get('role') if isinstance(msg, dict) else getattr(msg, 'role', '')
                content = msg.get('content') if isinstance(msg, dict) else getattr(msg, 'content', '')
                
                if role == 'system':
                    system_msg += str(content) + "\n"
                elif role == 'user':
                    user_msg += str(content) + "\n"
                elif role == 'assistant':
                    assistant_msg += str(content) + "\n"
            
            log_prompt(
                system=system_msg,
                user=user_msg,
                assistant=assistant_msg,
                context=operation_type or "LLM",
                available_tools=tools
            )
        except Exception as log_err:
             log_debug(f"Failed to log prompt: {log_err}", "WARNING")

        start_time = time.time()
        
        # Use specific model if provided, else let agent decide based on operation_type or default
        if model:
            response = await self.agent.query_llm(messages, tools, model=model, **kwargs)
        else:
            # If agent supports operation_type mapping internally
            response = await self.agent.query_llm(messages, tools, **kwargs)
            
        duration = time.time() - start_time
        
        # Log response
        try:
            log_response(response.content, context=operation_type or "LLM")
        except:
            pass
        
        # Stats tracking
        if self.statistics:
             model_name = getattr(response, 'model', 'unknown')
             # Rough token estimate
             input_tokens = sum(len(str(m)) for m in messages) // 4
             output_tokens = len(str(response.content)) // 4
             self.statistics.record_inference_event(
                 state=self.current_state.name if self.current_state else "UNKNOWN",
                 duration=duration,
                 tokens={"prompt_tokens": input_tokens, "completion_tokens": output_tokens, "total_tokens": input_tokens + output_tokens},
                 model=model_name,
                 context_type=operation_type or "orchestrator"
             )
        
        return response

    async def _query_llm_hierarchical(self, operation_type: str, messages: List[Dict], tools: Optional[List] = None, **kwargs):
        """Perform a two-step hierarchical query: Prep Model (Strategy) -> Exec Model (Action)."""
        
        # 1. Preparation Step
        prep_model = self.llm_settings.get_model_for_operation("preparation")
        if not prep_model and not self.preparation_agent:
            return await self._query_llm_with_timing(messages, tools, operation_type=operation_type, **kwargs)
            
        log_debug(f"Starting hierarchical preparation", "HIERARCHICAL")
        
        # Create preparation prompt
        memory_context = self.memory.read(max_characters=8000)
        local_graph_data = await self.knowledge_graph.to_readable_format()
        
        prep_prompt = create_hierarchical_preparation_prompt(
            query_text=self.current_query.text if self.current_query else "",
            memory_context=memory_context,
            local_graph_data=local_graph_data,
            last_llm_response=self.memory.get_last_llm_response(),
            next_step_tools=tools,
            local_exploration_results=self.local_exploration_results,
            remote_exploration_results=self.remote_exploration_results
        )
        
        # Query Preparation Model
        # Use preparation agent if available, else standard agent with prep model
        if self.preparation_agent:
            prep_response = await self.preparation_agent.query_llm(prep_prompt.get_messages())
        else:
            prep_response = await self._query_llm_with_timing(
                prep_prompt.get_messages(), 
                tools=None, 
                operation_type="preparation",
                model=prep_model
            )
            
        strategy = prep_response.content
        log_debug(f"Preparation Strategy: {strategy}", "HIERARCHICAL")
        self.memory.add(f"Strategic Plan: {strategy}", "System")

        # 2. Filter Tools based on Strategy
        filtered_tools = tools
        if tools and strategy:
             # Simple heuristic: if tool name is explicitly mentioned in strategy, keep it.
             # Or keep all search tools if "exploration" is mentioned.
             # For now, we trust the prompt to guide the execution model, 
             # but we can filter if the list is huge.
             # In this implementation, we will pass the strategy as context injection to the next step.
             pass

        # 3. Execution Step (with Strategy injected)
        # We inject the strategy into the user message or system prompt
        messages[-1]['content'] += f"\n\nStrategic Guidance:\n{strategy}"
        
        return await self._query_llm_with_timing(messages, filtered_tools, operation_type=operation_type, **kwargs)

    # --- Orchestrator Lifecycle ---
    
    async def process_user_query(self, query: str) -> Dict[str, Any]:
        """Process a user query using the State Machine."""
        # Ensure graph is connected
        if not await self.knowledge_graph.is_connected():
            await self.knowledge_graph.connect()

        self.original_query = Query(text=query)
        self.current_query = self.original_query
        self.statistics = create_statistics_collector(self.experiment_id, query, self.metacognition is not None)
        
        # Initial State
        self.current_state = LocalExplorationState() 
        self.current_turn = 0
        self._active_plan = None
        self._execution_history = []
        
        self.log(f"Starting query: {query}", level=20)
        
        self._running = True
        while self._running and self.current_turn < self.max_turns:
            self.current_turn += 1
            log_turn_separator(self.current_turn, "ORCHESTRATOR")
            
            # SNAPSHOT: Save graph state at start of turn for potential rollback
            try:
                snapshot = await self.knowledge_graph.create_snapshot()
                self.memory_manager.save_snapshot(self.current_turn, snapshot)
            except Exception as e:
                self.log(f"Snapshot failed: {e}", level=30, tag="WARNING")
            
            if self._event_callback and self.current_state:
                await self._event_callback({
                    "type": "agent_state",
                    "state": self.current_state.name,
                    "turn": self.current_turn,
                })

            try:
                # Delegate processing to the current state
                next_state = await self.current_state.process(self, query)
                
                # Check for transition
                if next_state != self.current_state:
                    self.log(f"Transitioning from {self.current_state.name} to {next_state.name}")
                    self._previous_state_name = self.current_state.name
                    self.current_state = next_state
                
                from core.states.standard_states import FinishedState, ProduceAnswerState
                if isinstance(self.current_state, FinishedState):
                    self.log("Reached Finished State.")
                    if hasattr(next_state, 'final_answer'):
                        self.final_answer = next_state.final_answer
                    break
                    
            except Exception as e:
                traceback.print_exc()
                self.log(f"Error in state {self.current_state.name}: {e}", tag="ERROR")
                self.final_answer = f"Error: {e}"
                break

        # TURN LIMIT REACHED: Final push to generate answer if not already finished
        if not self.final_answer or self.final_answer == "No Answer generated.":
            if self.current_turn >= self.max_turns:
                self.log("Turn limit reached without answer. Attempting a final ProduceAnswer turn.", level=20)
                try:
                    from core.states.standard_states import ProduceAnswerState
                    final_push_state = ProduceAnswerState()
                    # We might need to manually set current_turn or just call process once more
                    # But the loop already finished, so we just run the state process once.
                    result_state = await final_push_state.process(self, query)
                    if hasattr(result_state, 'final_answer'):
                        self.final_answer = result_state.final_answer
                except Exception as e:
                    self.log(f"Final ProduceAnswer attempt failed: {e}", tag="ERROR")
                
        # Finalize
        if self.statistics:
            info = self.final_answer or "No answer"
            try:
                 self.statistics.finalize(info, success=not info.startswith("Error"))
                 # Calculate stats path based on experiment ID
                 from pathlib import Path
                 stats_path = Path(f"experiments/{self.experiment_id}/statistics.json").resolve()
                 self.statistics.save_to_file(stats_path)
            except Exception as stat_error:
                self.log(f"Failed to save statistics: {stat_error}", tag="ERROR")
            
        final_graph = await self.knowledge_graph.get_whole_graph()
        if self._event_callback:
            await self._event_callback({
                "type": "session_complete",
                "answer": self.final_answer or "No Answer generated.",
                "graph_snapshot": final_graph,
                "turns_taken": self.current_turn,
            })

        return {
            "result": "Finished",
            "answer": self.final_answer or "No Answer generated.",
            "final_graph": final_graph,
            "turns_taken": self.current_turn,
            "max_turns": self.max_turns,
            "attempts": {
                "remote_explorations": len(self.remote_exploration_results),
                "local_explorations": len(self.local_exploration_results),
                "failures": []
            }
        }
