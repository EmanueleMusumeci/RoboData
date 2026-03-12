import json
import re
from typing import List, Dict, Any
from .base import Planner, PEEContext, SubGoal

class DefaultPlanner(Planner):
    """
    Default implementation of the Planner using an LLM.
    Generates a sequence of SubGoal tasks.
    """
    
    async def plan(self, context: PEEContext) -> List[SubGoal]:
        context.log("Generating high-level plan...")
        
        # 1. Gather context
        memory_context = context.memory.read(max_characters=4000)
        graph_data = await context.knowledge_graph.to_readable_format()
        
        # For planning, we assume we have access to ALL tools or a subset defined in config
        # Here we'll combine local and remote tools to give the planner a full picture
        local_tools = context.get_toolset("local_exploration")
        remote_tools = context.get_toolset("remote_exploration")
        update_tools = context.get_toolset("graph_update")
        
        all_tools = local_tools + remote_tools + update_tools
        # Deduplicate tools by name
        seen = set()
        unique_tools = []
        for t in all_tools:
            name = t['function']['name']
            if name not in seen:
                unique_tools.append(t)
                seen.add(name)
        
        tools_description = "\n".join([f"- {t['function']['name']}: {t['function']['description']}" for t in unique_tools])
        
        system_msg = f"""You are the Lead Architect for a Knowledge Graph Query Agent.
Your task is to break down a complex USER QUERY into a series of 1-4 logical SUB-GOALS.

GUIDELINES:
1. Break down the query into logical steps.
2. If info is found remotely, plan to UPDATE the graph.
3. Keep the plan modular.
4. Each sub-goal MUST use one of the exact 'tool_name' values from the AVAILABLE TOOLS list below. Do NOT invent tool names like "Remote Search" or "Update Graph".

AVAILABLE TOOLS:
{tools_description}

OUTPUT FORMAT:
Return a JSON array of objects:
[
  {{"intent": "...", "tool_name": "...", "priority": 1}},
  ...
]
Return ONLY the JSON. No markdown blocks.
"""

        user_msg = f"""QUERY: {context.blackboard.get('query', 'Unknown')}
CURRENT GRAPH STATE:
{graph_data}

RECENT HISTORY:
{memory_context}

Generate the logical plan:"""

        response = await context.query_llm(
            [{"role": "system", "content": system_msg}, {"role": "user", "content": user_msg}],
            operation_type="planner"
        )
        
        try:
            content = response.content.strip()
            # Robust JSON extraction
            json_match = re.search(r"(\{.*\}|\[.*\])", content, re.DOTALL)
            if json_match:
                content = json_match.group(1)
            
            plan_data = json.loads(content)
            
            subgoals = []
            for item in plan_data:
                subgoals.append(SubGoal(
                    intent=item.get("intent", "Task"),
                    tool_name=item.get("tool_name"),
                    priority=item.get("priority", 0)
                ))
            
            context.log(f"Planner generated {len(subgoals)} sub-goals.")
            return subgoals
            
        except Exception as e:
            context.log(f"Planner failed to parse response: {e}\nResponse: {response.content}", level=40, tag="ERROR")
            # Fallback: simple search goal
            return [SubGoal(intent="Search for information remotely", tool_name="search_entities")]
