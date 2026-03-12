from typing import Dict, List, Optional
from .prompts import PromptStructure, format_tool_results_for_prompt

def create_hierarchical_preparation_prompt(
    query_text: str, 
    memory_context: str, 
    local_graph_data: Optional[str] = None, 
    last_llm_response: Optional[str] = None, 
    next_step_tools: Optional[List] = None,
    local_exploration_results: Optional[List] = None,
    remote_exploration_results: Optional[List] = None
) -> PromptStructure:
    """Create prompt for the preparation model to strategize the next tool call."""
    
    tools_list = ""
    if next_step_tools:
        tools_list = "\n".join([f"- {tool['function']['name']}: {tool['function']['description']}" for tool in next_step_tools])

    system_prompt = (
        """You are a Strategic Query Planner. Your role is to analyze the current state of a knowledge discovery pipeline and decide on the BEST next action.
       
CRITICAL GUIDELINES:
1. STRICT TOOL ADHERENCE: You MUST ONLY choose a tool from the 'AVAILABLE TOOLS' list provided in the context. If a tool you want (e.g., 'search_entities') is NOT in the list, you must choose the best possible alternative from the listed tools.
2. DO NOT HALLUCINATE IDs: If you need a Wikidata Q-ID (e.g., Q25188) or a property ID (e.g., P57) but don't see it in the context, your action must be to find it, NOT guess it.
3. PROPERTY VS ENTITY: Property IDs start with 'P' (e.g., P57). Entity IDs start with 'Q' (e.g., Q25188). NEVER use a 'Q' ID as a property ID in tools like 'fetch_relationship_from_node'.
4. IF STUCK: If the current stage's tools are insufficient because IDs are missing, suggest moving to EVAL_LOCAL_DATA or REMOTE_GRAPH_EXPLORATION where search tools are available.
5. BE CONCISE: Focus on what information is missing and which tool provides it.

OUTPUT FORMAT:
Your response must follow this structure:
<reasoning>
Briefly explain what we know, what is missing, and why you chose the specific tool from the AVAILABLE TOOLS list.
</reasoning>
<strategy>
[ACTION_TYPE] (e.g., LOCAL_GRAPH_EXPLORATION, REMOTE_GRAPH_EXPLORATION)
TOOL: [tool_name]
ARGUMENTS: [natural language description of arguments]
</strategy>
"""
    )

    user_prompt = f'Current Query: "{query_text}"\n\nAnalyze the state and propose the next action.'
    
    context_parts = []
    
    if local_graph_data:
        context_parts.append(f"CURRENT LOCAL GRAPH DATA:\n{local_graph_data}")
    
    if local_exploration_results:
        context_parts.append(f"RECENT LOCAL RESULTS:\n{format_tool_results_for_prompt(local_exploration_results)}")
        
    if remote_exploration_results:
        context_parts.append(f"RECENT REMOTE RESULTS:\n{format_tool_results_for_prompt(remote_exploration_results)}")

    if last_llm_response:
        context_parts.append(f"LAST AGENT THOUGHTS:\n{last_llm_response}")

    context_parts.append(f"AVAILABLE TOOLS:\n{tools_list}")
    
    assistant_prompt = "RELEVANT CONTEXT:\n" + "\n\n".join(context_parts)
    
    return PromptStructure(
        system=system_prompt,
        user=user_prompt,
        assistant=assistant_prompt
    )

import json
from typing import Any

def create_planner_prompt(query_text: str, memory_context: str, local_graph_data: str, tools_list: List[Dict]) -> PromptStructure:
    """
    Creates a prompt for the High-Level Planner (Gemma-2B).
    Focus is on generating a logical sequence of intents, not exact JSON.
    """
    tools_desc = "\n".join([f"- {t['function']['name']}: {t['function']['description']}" for t in tools_list])
    
    system_msg = """You are a High-Level Planner for a Knowledge Graph exploration agent.
Your goal is to break down the user's query into a logical sequence of 1-3 distinct steps.
You have access to a list of tools.

OUTPUT FORMAT:
Return a JSON array of objects, where each object has:
- "intent": A natural language description of what to do (e.g., "Search for the related entities", "Fetch property values").
- "tool": The specific tool name to use.

Example:
[
    {"intent": "Search for the target concept to find its Wikidata ID", "tool": "search_entities"},
    {"intent": "Explore details and relationships of the identified node", "tool": "explore_entity_neighbors"}
]

Do NOT generate tool arguments. Only the INTENT and TOOL NAME.
If previous steps are shown in the context, your plan should only include the REMAINING steps necessary to answer the query."""

    user_msg = f"""QUERY: {query_text}

CONTEXT:
{memory_context}

GRAPH STATE:
{local_graph_data}

AVAILABLE TOOLS:
{tools_desc}

Provide your plan:"""
    
    return PromptStructure(system=system_msg, user=user_msg)

def create_refiner_prompt(intent: str, tool_schema: Dict[str, Any], guidance: str = "", history: str = "") -> PromptStructure:
    """
    Creates a prompt for the Refiner (Gemma-2B).
    Focus is on translating a single intent into specific JSON arguments for ONE tool.
    """
    schema_str = json.dumps(tool_schema, indent=2)
    
    system_msg = f"""You are a precise Tool Argument Refiner.
Your task is to convert a user INTENT into a valid JSON argument dictionary for the tool: "{tool_schema['function']['name']}".

TOOL SCHEMA:
{schema_str}

RULES:
1. Return ONLY the JSON dictionary. Wrap it in ```json ... ``` blocks if possible for better parsing.
2. Do NOT include any explanations or reasoning text.
3. Ensure strict adherence to the schema types.
4. If specific IDs are needed, LOOK for them in the PARENT CONTEXT or HISTORY.
5. PROPERTY DISCOVERY: If you need a specific property (e.g. "director") but don't have its P-ID, use a broader exploration tool find it or check the entity's property labels in the context.
6. If ID is unknown/missing, use "UNKNOWN" or leave empty if optional.
"""

    context_section = ""
    if history:
        context_section = f"EXECUTION HISTORY (DO NOT REPEAT COMPLETED ACTIONS):\n{history}\n\n"

    user_msg = f"""{context_section}INTENT: {intent}

{guidance}

Generate the JSON arguments (ONLY JSON):"""

    return PromptStructure(system=system_msg, user=user_msg)
