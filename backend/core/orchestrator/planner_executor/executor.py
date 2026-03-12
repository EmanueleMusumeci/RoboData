import json
import re
from typing import List, Dict, Any, Optional
from .base import Executor, PEEContext, SubGoal
from ..multi_stage.preparation_prompts import create_refiner_prompt

class AtomicExecutor(Executor):
    """
    Executes tasks using the Atomic Refinement pattern:
    1. Determine Tool
    2. Refine Arguments (LLM)
    3. Execute Tool
    """
    
    async def execute(self, context: PEEContext, goals: List[SubGoal]) -> List[SubGoal]:
        context.log(f"Executor starting for {len(goals)} goals.")
        
        for goal in goals:
            if goal.status == "completed":
                continue
                
            goal.status = "in_progress"
            try:
                context.log(f"Executing subgoal: {goal.intent}")
                
                # 1. Resolve Tool Schema
                # We need to find which "phase" this tool belongs to, or check all toolsets
                tool_name = goal.tool_name
                
                # MAPPING: Handle common hallucinations
                norm_name = tool_name.replace(" ", "").lower()
                mapping = {
                    "remotesearch": "search_entities",
                    "searchentities": "search_entities",
                    "search": "search_entities",
                    "externaldatasearch": "search_entities",
                    "knowledgegraphsearch": "search_entities",
                    "externaldatasourcesearch": "search_entities",
                    "searchengine": "search_entities",
                    "localgraph": "build_local_graph",
                    "localsearch": "build_local_graph",
                    "graphquery": "build_local_graph",
                    "updategraph": "fetch_node",
                    "graphupdate": "fetch_node",
                    "graphupdater": "fetch_node",
                    "knowledgegraphupdate": "fetch_node",
                    "localgraphupdate": "fetch_node",
                    "getentityinfo": "get_entity_info",
                    "exploreneighbors": "explore_entity_neighbors",
                    "exploreentityneighbors": "explore_entity_neighbors",
                    "remoteapi": "search_entities"
                }
                
                if norm_name in mapping:
                    mapped_name = mapping[norm_name]
                    context.log(f"Mapping hallucinated tool '{tool_name}' (norm: '{norm_name}') to '{mapped_name}'", level=30)
                    tool_name = mapped_name

                tool_schema = self._find_tool_schema(context, tool_name)
                
                if not tool_schema:
                    context.log(f"Tool {tool_name} not found. Skipping task.", level=30, tag="WARNING")
                    goal.status = "failed"
                    goal.result = f"Error: Tool {tool_name} not found."
                    continue
                
                # 2. Refine Arguments (using the Refiner / Gemma pattern)
                # Inject global memory context to prevent hallucinations
                global_memory = context.memory.read(max_characters=2000)
                history_context = f"GLOBAL MEMORY:\n{global_memory}\n\nPREVIOUS EXECUTION RESULTS:\n"
                
                # Add results from previous goals in this batch
                for prev_goal in goals:
                    if prev_goal.status == "completed":
                        history_context += f"- Task: {prev_goal.intent}\n  Result: {str(prev_goal.result)[:500]}\n"

                refiner_prompt = create_refiner_prompt(goal.intent, tool_schema, history=history_context)
                
                refiner_response = await context.query_llm(
                    refiner_prompt.get_messages(), 
                    tools=None, 
                    operation_type="preparation" 
                )
                
                refined_args = self._parse_refined_args(context, refiner_response.content)
                if refined_args is None:
                    context.log("Failed to parse refined arguments.", level=40, tag="ERROR")
                    goal.status = "failed"
                    goal.result = "Error: Invalid JSON from Refiner."
                    continue
                
                context.log(f"Refined Args for {tool_name}: {refined_args}")
                
                # 3. Execute Tool
                # We need to map tool_name to the correct toolbox for execution context_tag
                # For simplicity, we'll try to execute and let the context handle routing if needed
                result = await context.execute_tool(tool_name, refined_args, context_tag="pee_execution")
                
                goal.result = result
                goal.status = "completed"
                context.log(f"Subgoal completed: {goal.intent}")
                
            except Exception as e:
                context.log(f"Error executing subgoal {goal.intent}: {e}", level=40, tag="ERROR")
                goal.status = "failed"
                goal.result = str(e)
                
        return goals

    def _find_tool_schema(self, context: PEEContext, tool_name: str) -> Optional[Dict]:
        """Search for tool schema across all standard phases."""
        if not tool_name:
            return None
            
        phases = ["local_exploration", "remote_exploration", "graph_update", "execution", "evaluation", "planning"]
        for phase in phases:
            tools = context.get_toolset(phase)
            schema = next((t for t in tools if t['function']['name'] == tool_name), None)
            if schema:
                return schema
        return None

    def _parse_refined_args(self, context: PEEContext, content: str) -> Optional[Dict]:
        """Robustly extract and parse JSON from the refiner's response."""
        try:
            content = content.strip()
            # Try finding a JSON block first
            json_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", content, re.DOTALL)
            if json_match:
                json_str = json_match.group(1)
            else:
                # Fallback: look for the first '{' and last '}'
                start = content.find('{')
                end = content.rfind('}')
                if start != -1 and end != -1:
                    json_str = content[start:end+1]
                else:
                    json_str = content

            return json.loads(json_str)
        except Exception as e:
            context.log(f"JSON Parse Error: {e}", level=30)
            return None
