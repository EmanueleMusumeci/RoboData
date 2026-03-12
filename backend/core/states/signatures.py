"""
DSPy Signatures for State-based Planning.

These signatures define the input/output contracts for DSPy modules
used within the State pattern architecture.
"""

import dspy
from typing import List
from pydantic import BaseModel, Field


class AtomicIntent(BaseModel):
    """Represents a single atomic step in the execution plan."""
    tool_name: str = Field(alias="tool", description="The exact name of the tool to invoke (must match one of the available tool names)")
    intent: str = Field(description="Natural language description of what this step should accomplish")
    depends_on: List[int] = Field(default_factory=list, description="Indices of steps this depends on")

    class Config:
        populate_by_name = True


class PlanningSignature(dspy.Signature):
    """
    Signature for generating an atomic execution plan from a query.
    
    CRITICAL RULES:
    1. EXTREMELY CONCISE: Generate the MINIMUM number of steps needed.
    2. CHECK MEMORY: Do NOT duplicate steps that have already been completed or whose results are already in memory.
    3. NO VERIFICATION: Assume previous tool outputs are correct. Do not add steps to "confirm" or "verify" entities unless explicitly asked.
    4. PREFER SINGLE-SHOT: If a single tool call can answer the query, use only one step.
    5. ONLY use tool names from 'available_tools'.
    6. AVOID KNOWN FAILURES: Check 'known_failures' list and do NOT repeat those specific patterns/IDs.
    """
    query: str = dspy.InputField(desc="The user's natural language query")
    known_failures: str = dspy.InputField(desc="List of proven failure patterns/rules. You MUST avoid these (e.g. 'Do not use entity X').", default="")
    memory_context: str = dspy.InputField(desc="Context of what has been done so far, including previous tool outputs.")
    available_tools: str = dspy.InputField(desc="List of available tools (name: description). ONLY use tool names from this list.")
    plan: List[AtomicIntent] = dspy.OutputField(desc="Sequential list of atomic steps. Each step MUST include 'tool_name', 'intent', and 'depends_on'. tool_name MUST exactly match a name from available_tools.")


class RefinerSignature(dspy.Signature):
    """
    Signature for refining tool arguments for a specific atomic step.
    
    Input: The intent, tool schema, and previous results
    Output: Concrete tool call with validated arguments
    """
    intent: str = dspy.InputField(desc="Natural language description of what to accomplish")
    tool_schema: str = dspy.InputField(desc="JSON schema of the tool to invoke")
    previous_results: str = dspy.InputField(desc="Results from previous steps in the plan")
    tool_call: str = dspy.OutputField(desc="JSON-formatted tool call with concrete arguments")


class StateTransitionSignature(dspy.Signature):
    """
    Signature for determining the next state transition based on current context.
    
    CRITICAL RULES:
    1. LOOP DETECTION: If the 'memory_context' shows the same tool being called with the same arguments multiple times returning the same unsuccessful result, you MUST choose 'INVALIDATE_PLAN'.
    2. DATA INGESTION: If 'remote_results' contains valid data (entities/claims) that is NOT yet in 'local_graph', you MUST choose 'LOCAL_GRAPH_UPDATE'. Do not keep exploring remotely if you haven't saved what you found.
    3. SUFFICIENCY: Only choose 'EVAL_LOCAL_DATA' if the 'local_graph' contains the final answer.
    4. RECOVERY: Choose 'INVALIDATE_PLAN' if the current strategy is clearly not working (e.g. repeated 0 results, wrong entity IDs found).
    """
    query: str = dspy.InputField(desc="The original user query")
    local_graph: str = dspy.InputField(desc="Current local knowledge graph data.")
    memory_context: str = dspy.InputField(desc="Relevant history of actions and results.")
    remote_results: str = dspy.InputField(desc="Recent results from remote exploration.")
    metacognitive_suggestion: str = dspy.InputField(desc="Optional strategic guidance from a meta-observer agent.", default="")
    transition_options: str = dspy.InputField(desc="Valid next states comma-separated.")
    
    reasoning = dspy.OutputField(desc="Strategic reasoning for the transition, addressing metacognitive advice if present.")
    next_state = dspy.OutputField(desc="Must be one of the transition_options (e.g., LOCAL_GRAPH_UPDATE, REMOTE_GRAPH_EXPLORATION, PRODUCE_ANSWER).")

class ProduceAnswerSignature(dspy.Signature):
    """
    Generate a final natural language answer based on the accumulated local knowledge graph.
    
    CRITICAL INSTRUCTIONS:
    1. EVIDENCE-BACKED: Every claim in your answer MUST be backed by specific data from the 'local_graph'.
    2. CITATIONS: You MUST include citations to specific node IDs (e.g., Q123) or edge triples (e.g., (Q1, P2, Q3)) from the graph.
    3. PROOF SETS: Format your answer as a series of SENTENCE / SUPPORT SET pairs.
    
    FORMAT EXAMPLE:
    SENTENCE 1: Alice was born in London.
    SUPPORT SET 001: (Q456, P19, Q789)  # (Alice, born in, London)
    
    SENTENCE 2: She is a scientist.
    SUPPORT SET 002: (Q456, P106, Q101) # (Alice, occupation, scientist)
    
    FINAL ANSWER: [The complete, flowing answer combining the sentences above]
    """
    query = dspy.InputField(desc="The original user query.")
    local_graph = dspy.InputField(desc="Textual representation of the local knowledge graph.")
    execution_history = dspy.InputField(desc="Summary of actions and gathered information.")
    
    answer = dspy.OutputField(desc="Comprehensive answer with clear SENTENCE/SUPPORT SET pairs and a final summary.")
    confidence_score = dspy.OutputField(desc="Score from 0.0 to 1.0 reflecting confidence in the answer based on available evidence.")
