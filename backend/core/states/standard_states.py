from .base_state import State, StateContext
from typing import Dict, Any, List, Optional
import json
import uuid

_GRAPH_WRITE_TOOLS = {
    "fetch_node": "add_node",
    "fetch_relationship_from_node": "add_edge",
    "fetch_relationship_to_node": "add_edge",
    "remove_node": "remove_node",
    "remove_edge": "remove_edge",
    "add_node": "add_node",
    "add_edge": "add_edge",
}

# Import prompts from the original location for now
from ..orchestrator.multi_stage.prompts import (
    create_local_exploration_prompt,
    create_local_evaluation_prompt,
    create_remote_exploration_prompt,
    create_remote_evaluation_prompt,
    create_graph_update_prompt,
    format_tool_results_for_prompt
)
from ..orchestrator.multi_stage.utils import (
    should_continue_local_exploration,
    has_sufficient_local_data,
    remote_exploration_successful,
    is_remote_data_relevant,
    graph_update_successful
)

class LocalExplorationState(State):
    def __init__(self):
        super().__init__("LOCAL_EXPLORATION")
        self._toolbox = None

    def get_toolbox(self, context: StateContext) -> Any:
        # Lazy initialization
        if self._toolbox:
            return self._toolbox
            
        from ..toolbox.toolbox import Toolbox
        from ..toolbox.graph.graph_tools import FindNodesTool, GetNeighborsTool, CypherQueryTool
        
        tb = Toolbox()
        # Initialize tools
        tb.register_tool(FindNodesTool())
        tb.register_tool(GetNeighborsTool())
        tb.register_tool(CypherQueryTool())
        self._toolbox = tb
        return self._toolbox

    async def process(self, context: StateContext, input_message: str) -> State:
        context.log("Starting Local Exploration", level=10) # DEBUG
        
        # 1. Gather Data
        memory_context = context.memory.read(max_characters=8000)
        local_graph_data = await context.knowledge_graph.to_readable_format()
        
        # PROMPT OPTIMIZATION: Skip local exploration if graph is empty
        if not local_graph_data or "No entities found" in local_graph_data or len(local_graph_data) < 20:
             context.log("Local graph is empty, skipping to REMOTE_GRAPH_EXPLORATION", level=20)
             return RemoteExplorationState()
        
        # 2. Results from previous steps
        local_results = context.local_exploration_results
        
        # 3. Strategy Selection
        use_atomic = getattr(context.llm_settings, 'use_atomic_execution', False)
        use_dspy = getattr(context.llm_settings, 'use_dspy_planner', False)
        
        if use_atomic and use_dspy:
            # DSPy-based Atomic Execution
            from .planner import DSPyPlanner, initialize_dspy_for_state
            
            # Lazy DSPy initialization
            if not hasattr(context, '_dspy_initialized'):
                success = initialize_dspy_for_state(context.llm_settings)
                context._dspy_initialized = success
                if not success:
                    context.log("DSPy initialization failed, falling back to prompt-based planning", level=30, tag="WARNING")
                    use_dspy = False
            
            if use_dspy:
                # Get tools description
                toolbox = self.get_toolbox(context)
                tools_list = toolbox.get_openai_tools(concise=getattr(context.llm_settings, 'use_concise_tools', False))
                tools_description = "\n".join([f"- {tool['function']['name']}: {tool['function']['description']}" 
                                              for tool in tools_list])
                
                # INJECTION: Get known failures from AgenticMemoryManager
                known_failures = context.memory_manager.get_known_failures_text() if hasattr(context, 'memory_manager') else ""
                
                # Generate plan using DSPy
                planner = DSPyPlanner()
                plan = planner(
                    query=context.current_query.text,
                    known_failures=known_failures,
                    available_tools=tools_description
                )
                
                if plan:
                    # Convert AtomicIntent objects to dict format expected by executor
                    plan_dicts = [{"tool_name": intent.tool_name, 
                                   "intent": intent.intent,
                                   "depends_on": intent.depends_on} 
                                  for intent in plan]
                    await self._execute_atomic_plan(context, plan_dicts, "local_exploration")
                    response_text_for_eval = f"Executed DSPy Plan: {len(plan)} steps"
                else:
                    context.log("DSPy planner returned empty plan", level=40, tag="ERROR")
                    response_text_for_eval = "Planning Failed"
        
        elif use_atomic:
            # Traditional prompt-based atomic execution
            from ..orchestrator.multi_stage.preparation_prompts import create_planner_prompt
            
            # BLACKBOARD CHECK: Resume if plan exists and matches current state/needs
            uncompleted_steps = [s for s in (context.active_plan or []) if not s.get("completed")]
            if uncompleted_steps:
                context.log(f"Resuming existing atomic plan ({len(uncompleted_steps)} steps remaining)", level=10)
                await self._execute_atomic_plan(context, context.active_plan, "local_exploration")
                response_text_for_eval = f"Resumed Plan: {len(uncompleted_steps)} steps"
            else:
                toolbox = self.get_toolbox(context)
                tools_list = toolbox.get_openai_tools(concise=getattr(context.llm_settings, 'use_concise_tools', False))
                
                planner_prompt = create_planner_prompt(
                    query_text=context.current_query.text,
                    memory_context=memory_context,
                    local_graph_data=local_graph_data,
                    tools_list=tools_list
                )
                
                response = await context.query_llm(
                    planner_prompt.get_messages(), 
                    tools=None, 
                    operation_type="planner"
                )
                
                try:
                    content = response.content.strip()
                    if "```json" in content:
                        content = content.split("```json")[1].split("```")[0].strip()
                    elif "```" in content:
                        content = content.split("```")[1].strip()
                        
                    plan = json.loads(content)
                    await self._execute_atomic_plan(context, plan, "local_exploration")
                    response_text_for_eval = f"Executed Plan: {content}"
                except Exception as e:
                    context.log(f"Planning failed: {e}", level=40, tag="ERROR")
                    response_text_for_eval = "Planning Failed"
        
        else:
            # Standard Execution
            toolbox = self.get_toolbox(context)
            tools = toolbox.get_openai_tools(concise=getattr(context.llm_settings, 'use_concise_tools', False))
            
            prompt = create_local_exploration_prompt(
                query_text=context.current_query.text,
                memory_context=memory_context,
                local_graph_data=local_graph_data,
                local_exploration_results=local_results,
                last_llm_response=context.memory.get_last_llm_response(),
                next_step_tools=tools,
                last_stage_name=context.previous_state_name,
                include_tools_text=getattr(context.llm_settings, 'include_tools_text', True)
            )
            
            response = await context.query_llm(
                prompt.get_messages(), 
                tools=tools,
                operation_type="exploration"
            )
            await context.execute_tool_calls(response, "local_exploration")
            response_text_for_eval = response.content

        # 4. Transition Logic
        updated_graph_data = await context.knowledge_graph.to_readable_format()
        
        if await should_continue_local_exploration({"response": response_text_for_eval}): 
             return self # Loop
        else:
             return EvaluationState("EVAL_LOCAL_DATA")

class EvaluationState(State):
    def __init__(self, eval_type: str):
        super().__init__(eval_type)
        self.eval_type = eval_type 
        self._toolbox = None
        
    def get_toolbox(self, context: StateContext) -> Any:
        if self._toolbox: return self._toolbox
        from ..toolbox.toolbox import Toolbox
        # Eval usually has no tools, or maybe a 'stop' tool? 
        # For now, return empty toolbox
        self._toolbox = Toolbox()
        return self._toolbox

    async def process(self, context: StateContext, input_message: str) -> State:
        context.log(f"Starting Evaluation: {self.eval_type}")
        
        # Determine strict or flexible transition based on type
        is_remote_eval = (self.eval_type == "EVAL_REMOTE_DATA")
        
        # DSPy-based Evaluation
        from .signatures import StateTransitionSignature
        import dspy
        
        # Gather inputs
        memory_content = context.memory.read(max_characters=6000)
        
        # Use concise prompt format for graph data
        if getattr(context.knowledge_graph, 'to_prompt_format', None):
             local_graph_data = await context.knowledge_graph.to_prompt_format()
        else:
             local_graph_data = await context.knowledge_graph.to_readable_format()
        
        if not hasattr(context, '_dspy_initialized'):
            # Use evaluation model if available, else default
            eval_model = context.llm_settings.evaluation_model or context.llm_settings.model
            from .planner import initialize_dspy_for_state, create_dspy_lm
            success = initialize_dspy_for_state(context.llm_settings, model_override=eval_model)
            context._dspy_initialized = success
            if not success:
                context.log("DSPy initialization failed for evaluation", level=30, tag="WARNING")
        
        # Determine evaluation model (might differ from global)
        eval_model_name = context.llm_settings.evaluation_model
        eval_lm = None
        if eval_model_name:
             # Create specific LM for evaluation context
             from .planner import create_dspy_lm
             try:
                 eval_lm = create_dspy_lm(eval_model_name)
             except Exception as e:
                 context.log(f"Failed to create evaluation LM {eval_model_name}: {e}", level=30)

        # EXECUTE METACOGNITION (if enabled and not already run this turn)
        metacognitive_suggestion = ""
        if hasattr(context, 'metacognition') and context.metacognition:
            # Gather state for metacognition
            history_text = "\n".join(context.execution_history[-10:])
            outcome_text = f"Current local graph data: {local_graph_data[:500]}..."
            
            # Run metacognitive cycle
            # Run metacognitive cycle
            meta_result = await context.metacognition.process_metacognitive_cycle(
                action_sequence=history_text,
                task_outcome=outcome_text,
                query=context.current_query.text,
                current_turn=context.current_turn,
                max_turns=context.max_turns
            )
            
            metacognitive_suggestion = meta_result.get("suggestion") or ""
            
            if metacognitive_suggestion:
                context.log(f"Metacognitive Suggestion: {metacognitive_suggestion}", level=20)
                
            # Record statistics
            if hasattr(context, 'statistics') and context.statistics and meta_result.get("tokens"):
                 context.statistics.record_metacognition_event(
                     state="EVALUATION",
                     duration=meta_result.get("duration", 0.0),
                     suggestion=metacognitive_suggestion,
                     tokens=meta_result.get("tokens"),
                     model=meta_result.get("model")
                 )

        # Create evaluator module - FAST PATH (Predict, not ChainOfThought)
        evaluator = dspy.Predict(StateTransitionSignature)
        
        # Execute evaluation
        try:
            # Force ProduceAnswer if turns are low
            if context.current_turn >= context.max_turns - 1:
                context.log("Urgent: Last turns reached. Forcing transition to PRODUCE_ANSWER.", level=20)
                return ProduceAnswerState()

            # Execute with specific LM if configured
            if eval_lm:
                with dspy.context(lm=eval_lm):
                    result = evaluator(
                        query=context.current_query.text,
                        local_graph=local_graph_data,
                        memory_context=memory_content,
                        remote_results="\n".join(context.execution_history[-10:]) or "No remote results yet.",
                        metacognitive_suggestion=metacognitive_suggestion,
                        transition_options="LOCAL_GRAPH_UPDATE, REMOTE_GRAPH_EXPLORATION, PRODUCE_ANSWER"
                    )
            else:
                 result = evaluator(
                    query=context.current_query.text,
                    local_graph=local_graph_data,
                    memory_context=memory_content,
                    remote_results="\n".join(context.execution_history[-10:]) or "No remote results yet.",
                    metacognitive_suggestion=metacognitive_suggestion,
                    transition_options="LOCAL_GRAPH_UPDATE, REMOTE_GRAPH_EXPLORATION, PRODUCE_ANSWER"
                )
            
            decision = result.next_state.strip().split('\n')[0].strip()
            reasoning = result.reasoning
            context.log(f"Evaluation Decision: {decision} | Reasoning: {reasoning}")
            
            # Helper to map decision to State
            if decision == "LOCAL_GRAPH_UPDATE":
                return GraphUpdateState()
            elif decision == "EVAL_LOCAL_DATA":
                return EvaluationState("EVAL_LOCAL_DATA") if is_remote_eval else LocalExplorationState()
            elif decision == "REMOTE_GRAPH_EXPLORATION":
                return RemoteExplorationState()
            elif decision == "INVALIDATE_PLAN":
                context.log("Invalidating current plan due to new information - Triggering Failure Recovery", level=20)
                from .failure_recovery import FailureRecoveryState
                return FailureRecoveryState(reasoning=reasoning)
            elif decision == "PRODUCE_ANSWER":
                return ProduceAnswerState()
            
            # Fallbacks for legacy/mixed types
            if "PRODUCE" in decision or (not is_remote_eval and decision == "EVAL_LOCAL_DATA"):
                 return ProduceAnswerState()

            # Default fallback
            return RemoteExplorationState() if is_remote_eval else LocalExplorationState()
            
        except Exception as e:
            context.log(f"DSPy Evaluation failed: {e}", level=40, tag="ERROR")
            # Fallback to safe defaults
            return RemoteExplorationState() if is_remote_eval else LocalExplorationState()

class RemoteExplorationState(State):
    def __init__(self):
        super().__init__("REMOTE_EXPLORATION")
        self._toolbox = None
        
    def get_toolbox(self, context: StateContext) -> Any:
        if self._toolbox: 
            return self._toolbox
        # Get remote exploration toolbox from context (injected by orchestrator)
        # This contains tools like WebSearch, WikidataQuery, etc.
        if getattr(context, 'remote_exploration_toolbox', None):
            self._toolbox = context.remote_exploration_toolbox
        else:
            from ..toolbox.toolbox import Toolbox
            self._toolbox = Toolbox()
        return self._toolbox

    async def process(self, context: StateContext, input_message: str) -> State:
        context.log("Starting Remote Exploration")
        
        # 1. Gather context
        memory_context = context.memory.read(max_characters=8000)
        
        # 2. Strategy Selection
        use_atomic = getattr(context.llm_settings, 'use_atomic_execution', False)
        planner_mode = getattr(context.llm_settings, 'planner_mode', 'none')
        
        executed_atomic = False
        
        if use_atomic and planner_mode == 'dspy':
            # DSPy-based Atomic Execution
            from .planner import DSPyPlanner, initialize_dspy_for_state, create_dspy_lm
            
            # BLACKBOARD CHECK: Resume if plan exists
            uncompleted_steps = [s for s in (context.active_plan or []) if not s.get("completed")]
            if uncompleted_steps:
                context.log(f"Resuming existing atomic plan ({len(uncompleted_steps)} steps remaining)", level=10)
                await self._execute_atomic_plan(context, context.active_plan, "remote_exploration")
                response_text_for_eval = f"Resumed Plan: {len(uncompleted_steps)} steps"
                executed_atomic = True
            else:
                # Lazy DSPy initialization
                planner_model = context.llm_settings.planner_model
                if not hasattr(context, '_dspy_initialized'):
                    success = initialize_dspy_for_state(context.llm_settings, model_override=planner_model)
                    context._dspy_initialized = success
                    if not success:
                        context.log("DSPy initialization failed, falling back to prompt-based planning", level=30, tag="WARNING")
                        # Fallthrough to lower priority modes will be tricky with if/else, so we use flags or re-checks
                        # But simpler: if dspy fails init, we just set mode to prompt for this run
                        planner_mode = 'prompt' 

                # Check if we should still do dspy (after potential fallback)
                if planner_mode == 'dspy' and getattr(context, '_dspy_initialized', False):
                    # Get tools description
                    toolbox = self.get_toolbox(context)
                    tools_list = toolbox.get_openai_tools(concise=getattr(context.llm_settings, 'use_concise_tools', False))
                    tools_description = "\n".join([f"- {tool['function']['name']}: {tool['function']['description']}" 
                                                  for tool in tools_list])
                    
                    # Create specific LM for planner if configured
                    planner_lm = None
                    if planner_model:
                         try:
                             planner_lm = create_dspy_lm(planner_model)
                         except Exception as e:
                             context.log(f"Failed to create planner LM {planner_model}: {e}", level=30)
    
                    # Generate plan using DSPy
                    # Use concise memory view to reduce prompt size and latency
                    memory_view = context.memory.read_planner_view(max_items=20)
                    
                    # INJECTION: Get known failures from AgenticMemoryManager
                    known_failures = context.memory_manager.get_known_failures_text() if hasattr(context, 'memory_manager') else ""
                    
                    planner = DSPyPlanner(lm=planner_lm)
                    plan = planner(
                        query=context.current_query.text,
                        known_failures=known_failures,
                        available_tools=tools_description,
                        memory_context=memory_view
                    )
                    
                    if plan:
                        # Convert AtomicIntent objects to dict format expected by executor
                        plan_dicts = [{"tool_name": intent.tool_name, 
                                       "intent": intent.intent,
                                       "depends_on": intent.depends_on} 
                                      for intent in plan]
                        await self._execute_atomic_plan(context, plan_dicts, "remote_exploration")
                        response_text_for_eval = f"Executed DSPy Plan: {len(plan)} steps"
                        executed_atomic = True
                    else:
                        context.log("DSPy planner returned empty plan", level=40, tag="ERROR")
                        response_text_for_eval = "Planning Failed"
        
        # Check 'prompt' mode (which might be set as fallback above)
        if not executed_atomic and use_atomic and planner_mode == 'prompt':
            # Traditional prompt-based atomic execution
            from ..orchestrator.multi_stage.preparation_prompts import create_planner_prompt
            
            # BLACKBOARD CHECK: Resume if plan exists and matches current state/needs
            uncompleted_steps = [s for s in (context.active_plan or []) if not s.get("completed")]
            if uncompleted_steps:
                context.log(f"Resuming existing atomic plan ({len(uncompleted_steps)} steps remaining)", level=10)
                await self._execute_atomic_plan(context, context.active_plan, "remote_exploration")
                response_text_for_eval = f"Resumed Plan: {len(uncompleted_steps)} steps"
                executed_atomic = True
            else:
                toolbox = self.get_toolbox(context)
                tools_list = toolbox.get_openai_tools(concise=getattr(context.llm_settings, 'use_concise_tools', False))
                
                # Use planner model for prompt-based planning too if available
                planner_model = context.llm_settings.planner_model or context.llm_settings.model
                
                # INJECTION: Get known failures from AgenticMemoryManager
                known_failures = context.memory_manager.get_known_failures_text() if hasattr(context, 'memory_manager') else ""
                
                planner_prompt = create_planner_prompt(
                    query_text=context.current_query.text,
                    memory_context=memory_context + (f"\n\nKNOWN FAILURES/BAD PATTERNS:\n{known_failures}" if known_failures else ""),
                    local_graph_data="",  # No local graph for remote
                    tools_list=tools_list
                )
                
                response = await context.query_llm(
                    planner_prompt.get_messages(), 
                    tools=None, 
                    operation_type="planner",
                    model=planner_model # Use specific model
                )
                
                try:
                    content = response.content.strip()
                    if "```json" in content:
                        content = content.split("```json")[1].split("```")[0].strip()
                    elif "```" in content:
                        content = content.split("```")[1].strip()
                        
                    plan = json.loads(content)
                    await self._execute_atomic_plan(context, plan, "remote_exploration")
                    response_text_for_eval = f"Executed Plan: {content}"
                    executed_atomic = True
                except Exception as e:
                    context.log(f"Planning failed: {e}", level=40, tag="ERROR")
                    response_text_for_eval = "Planning Failed"
        
        # Fallback to Standard Execution
        if not executed_atomic:
            # Standard Execution (No atomic plan)
            toolbox = self.get_toolbox(context)
            tools = toolbox.get_openai_tools(concise=getattr(context.llm_settings, 'use_concise_tools', False))
            
            from ..orchestrator.multi_stage.prompts import create_remote_exploration_prompt
            prompt = create_remote_exploration_prompt(
                query_text=context.current_query.text,
                memory_context=memory_context,
                next_step_tools=tools,
                last_stage_name=context.previous_state_name,
                remote_exploration_results=context.remote_exploration_results,
                include_tools_text=getattr(context.llm_settings, 'include_tools_text', True)
            )
            
            # Use exploration model if configured
            exploration_model = context.llm_settings.exploration_model or context.llm_settings.model
            
            response = await context.query_llm(
                prompt.get_messages(), 
                tools=tools, 
                operation_type="exploration",
                model=exploration_model
            )
            await context.execute_tool_calls(response, "remote_exploration")
            response_text_for_eval = response.content

        # Transition to evaluation
        return EvaluationState("EVAL_REMOTE_DATA")

class GraphUpdateState(State):
    def __init__(self):
        super().__init__("GRAPH_UPDATE")
        self._toolbox = None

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

    async def _guarded_execute(
        self, context: StateContext, tool_name: str, args: dict, context_tag: str, rationale: str = ""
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

    async def _execute_single_tool(
        self, context: StateContext, tool_name: str, refined_args: dict, phase: str
    ) -> str:
        return await self._guarded_execute(context, tool_name, refined_args, phase)

    def get_toolbox(self, context: StateContext) -> Any:
        if self._toolbox: 
            return self._toolbox
        # Get graph update toolbox from context (injected by orchestrator)
        if getattr(context, 'graph_update_toolbox', None):
            self._toolbox = context.graph_update_toolbox
        else:
            from ..toolbox.toolbox import Toolbox
            self._toolbox = Toolbox()
        return self._toolbox
        
    async def process(self, context: StateContext, input_message: str) -> State:
        context.log("Starting Graph Update")
        
        # 1. Gather context
        memory_context = context.memory.read(max_characters=4000)
        local_graph_data = await context.knowledge_graph.to_prompt_format()
        
        # 2. Strategy Selection
        use_atomic = getattr(context.llm_settings, 'use_atomic_execution', False)
        planner_mode = getattr(context.llm_settings, 'planner_mode', 'none')
        
        executed_atomic = False
        
        if use_atomic and planner_mode == 'dspy':
            # DSPy-based Atomic Execution
            from .planner import DSPyPlanner, initialize_dspy_for_state, create_dspy_lm
            
            # BLACKBOARD CHECK: Resume if plan exists
            uncompleted_steps = [s for s in (context.active_plan or []) if not s.get("completed")]
            if uncompleted_steps:
                context.log(f"Resuming existing graph update plan ({len(uncompleted_steps)} steps remaining)", level=10)
                await self._execute_atomic_plan(context, context.active_plan, "graph_update")
                response_text_for_eval = f"Resumed Plan: {len(uncompleted_steps)} steps"
                executed_atomic = True
            else:
                # Lazy DSPy initialization
                planner_model = context.llm_settings.planner_model
                if not hasattr(context, '_dspy_initialized'):
                    success = initialize_dspy_for_state(context.llm_settings, model_override=planner_model)
                    context._dspy_initialized = success
                    if not success:
                        context.log("DSPy initialization failed, falling back to standard execution", level=30, tag="WARNING")
                        # Fallthrough to standard execution
                
                # Check if we should still do dspy (after potential fallback)
                if planner_mode == 'dspy' and getattr(context, '_dspy_initialized', False):
                    # Get tools description
                    toolbox = self.get_toolbox(context)
                    tools_list = toolbox.get_openai_tools(concise=getattr(context.llm_settings, 'use_concise_tools', False))
                    tools_description = "\n".join([f"- {tool['function']['name']}: {tool['function']['description']}" 
                                                  for tool in tools_list])
                    
                    # Create specific LM for planner if configured
                    planner_lm = None
                    if planner_model:
                         try:
                             planner_lm = create_dspy_lm(planner_model)
                         except Exception as e:
                             context.log(f"Failed to create planner LM {planner_model}: {e}", level=30)
    
                    # Generate plan using DSPy
                    # Use concise memory view to reduce prompt size and latency
                    memory_view = context.memory.read_planner_view(max_items=20)
                    planner = DSPyPlanner(lm=planner_lm)
                    
                    # Explicitly target graph update tools
                    task_prompt = (
                        f"Original Query: {context.current_query.text}\n"
                        f"Current Goal: Save new information to the local graph.\n"
                        f"Rules: Use 'fetch_node' to import entities. Do NOT use exploration tools like 'get_entity_info' or 'search_entities'."
                    )
                    
                    plan = planner(
                        query=task_prompt,
                        available_tools=tools_description,
                        memory_context=memory_view
                    )
                    
                    if plan:
                        # Convert AtomicIntent objects to dict format expected by executor
                        plan_dicts = [{"tool_name": intent.tool_name, 
                                       "intent": intent.intent,
                                       "depends_on": intent.depends_on} 
                                      for intent in plan]
                        await self._execute_atomic_plan(context, plan_dicts, "graph_update")
                        response_text_for_eval = f"Executed DSPy Plan: {len(plan)} steps"
                        executed_atomic = True
                    else:
                        context.log("DSPy planner returned empty plan", level=40, tag="ERROR")
                        response_text_for_eval = "Planning Failed"
        
        # If not atomic or planning failed/skipped, fallback to standard execution
        if not executed_atomic:
            # Standard Execution
            toolbox = self.get_toolbox(context)
            tools = toolbox.get_openai_tools(concise=getattr(context.llm_settings, 'use_concise_tools', False))
            
            from ..orchestrator.multi_stage.prompts import create_graph_update_prompt
            prompt = create_graph_update_prompt(
                query_text=context.current_query.text,
                memory_context=memory_context,
                remote_data=context.remote_exploration_results,
                local_graph_data=local_graph_data,
                next_step_tools=tools,
                last_stage_name=context.previous_state_name,
                include_tools_text=getattr(context.llm_settings, 'include_tools_text', True)
            )
            
            # Use update model if configured
            update_model = context.llm_settings.update_model or context.llm_settings.model
            
            response = await context.query_llm(
                prompt.get_messages(),
                tools=tools,
                operation_type="update",
                model=update_model
            )
            if response.tool_calls:
                for tool_call in response.tool_calls:
                    if isinstance(tool_call, dict):
                        tool_name = tool_call.get("function", {}).get("name")
                        args_str = tool_call.get("function", {}).get("arguments", "{}")
                    else:
                        tool_name = tool_call.function.name
                        args_str = tool_call.function.arguments
                    try:
                        args = json.loads(args_str)
                        await self._guarded_execute(context, tool_name, args, "graph_update")
                    except Exception as e:
                        context.log(f"Failed to execute graph update tool {tool_name}: {e}", level=40, tag="ERROR")
            response_text_for_eval = response.content
            
        # Transition to evaluation
        return EvaluationState("EVAL_LOCAL_DATA")

class ProduceAnswerState(State):
    def __init__(self):
        super().__init__("PRODUCE_ANSWER")
        self._toolbox = None
        
    def get_toolbox(self, context: StateContext) -> Any:
        if self._toolbox: return self._toolbox
        from ..toolbox.toolbox import Toolbox
        self._toolbox = Toolbox()
        return self._toolbox
    
    async def process(self, context: StateContext, input_message: str) -> State:
        context.log("Generating Final Answer", level=20)
        
        # Gather information for the answer
        local_graph_data = await context.knowledge_graph.to_readable_format()
        history_context = "\n".join(context.execution_history[-15:])
        
        from .signatures import ProduceAnswerSignature
        import dspy
        
        # Configure model
        eval_model = context.llm_settings.evaluation_model or context.llm_settings.model
        from .planner import initialize_dspy_for_state
        initialize_dspy_for_state(context.llm_settings, model_override=eval_model)
        
        # Generation
        generator = dspy.Predict(ProduceAnswerSignature)
        try:
            result = generator(
                query=context.current_query.text,
                local_graph=local_graph_data,
                execution_history=history_context
            )
            
            context.log(f"Answer Produced with confidence: {result.confidence_score}", level=20)
            return FinishedState(final_answer=result.answer)
        except Exception as e:
            context.log(f"Answer generation failed: {e}", level=40, tag="ERROR")
            return FinishedState(final_answer=f"Error generating answer: {e}")

class FinishedState(State):
    def __init__(self, final_answer: str = None):
        super().__init__("FINISHED")
        self.final_answer = final_answer
        self._toolbox = None
        
    def get_toolbox(self, context: StateContext) -> Any:
        if self._toolbox: return self._toolbox
        from ..toolbox.toolbox import Toolbox
        self._toolbox = Toolbox()
        return self._toolbox
    
    async def process(self, context: StateContext, input_message: str) -> State:
        return self
