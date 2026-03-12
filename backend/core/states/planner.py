"""
DSPy-based Planner Module for State-centric Execution.

This module encapsulates DSPy logic for generating atomic execution plans.
The planner is transparent to the Orchestrator and lives entirely within
the LocalExplorationState abstraction.
"""

import dspy
from typing import List, Optional
from .signatures import PlanningSignature, AtomicIntent
import logging

logger = logging.getLogger(__name__)


class DSPyPlanner(dspy.Module):
    """
    DSPy module for robust atomic plan generation.
    
    Uses TypedPredictor to enforce structured output, eliminating
    JSON parsing errors.
    """
    
    def __init__(self, lm=None):
        super().__init__()
        # Use simple Predict for structured output with local models to reduce latency 
        # and improve adherence to schema by avoiding reasoning-induced drift.
        self.lm = lm
        self.planner = dspy.Predict(PlanningSignature)
    
    def forward(self, query: str, available_tools: str, memory_context: str = "", known_failures: str = "") -> List[AtomicIntent]:
        """
        Generate an atomic execution plan from a query.
        
        Args:
            query: User's natural language query
            available_tools: Description of available tools
            memory_context: Context of previous executions
            known_failures: List of known failure patterns to avoid
            
        Returns:
            List of AtomicIntent objects representing the plan
        """
        try:
            logger.info("Generating plan with DSPy...")
            print(f"--- DSPy Planning Start (Query: {query[:50]}...) ---", flush=True)
            
            # Use configured LM if provided
            if self.lm:
                with dspy.context(lm=self.lm):
                    result = self.planner(
                        query=query,
                        available_tools=available_tools,
                        memory_context=memory_context,
                        known_failures=known_failures
                    )
            else:
                result = self.planner(
                    query=query,
                    available_tools=available_tools,
                    memory_context=memory_context,
                    known_failures=known_failures
                )

            print(query)
            print("--- DSPy Planning Completed ---", flush=True)
            import pprint
            print(pprint.pprint(result))

            logger.info(f"DSPy plan generated: {result.plan}")
            return result.plan
        except Exception as e:
            logger.error(f"DSPy planner failed: {e}")
            print(f"--- DSPy Planning Failed: {e} ---", flush=True)
            # Return empty plan on failure
            return []


def create_dspy_lm(model_name: str) -> dspy.LM:
    """Create a DSPy LM instance for a specific model."""
    try:
        # Simplified creation for local models
        # Note: Ollama via OpenAI compatibility usually expects 'llama3.1:8b', but DSPy might want 'openai/llama3.1:8b'
        provider = "openai"
        if "/" not in model_name and not model_name.startswith("gpt"):
             provider, model = "openai", model_name
        else:
             provider, model = model_name.split("/", 1) if "/" in model_name else ("openai", model_name)
             
        # Normalize provider
        if provider == "openai" and "gpt" not in model:
             # Likely a local model passed as "openai/llama3"
             api_base = "http://localhost:11434/v1"
             api_key = "ollama"
        else:
             api_base = None
             api_key = None # Let environment handle it
             
        lm = dspy.LM(
            model=f"{provider}/{model}" if "/" not in model else model,  # DSPy provider prefix
            api_base=api_base,
            api_key=api_key,
            temperature=0.1,  # Lower temperature for planning
            max_tokens=2048
        )
        return lm
    except Exception as e:
        logger.error(f"Failed to create DSPy LM for {model_name}: {e}")
        raise

def initialize_dspy_for_state(llm_settings, model_override: Optional[str] = None) -> bool:
    """
    Initialize DSPy with the configured LLM.
    
    This is called lazily from States when atomic execution is enabled.
    Returns True if successful, False otherwise.
    
    Args:
        llm_settings: LLMSettings object from context
        model_override: Optional specific model name
        
    Returns:
        True if DSPy was successfully configured
    """
    try:
        # Determine model to use
        # Priority: Override > Planner Model > Preparation Model > Default Model
        model_name = model_override or llm_settings.planner_model or llm_settings.preparation_model or llm_settings.model
        
        lm = create_dspy_lm(model_name)
        dspy.settings.configure(threads=1, show_progress=True) # Configure global settings, but not necessarily global LM if using context
        # Check if we should set global LM (only if not using context per call)
        # For backward compatibility, we set it as default
        dspy.settings.configure(lm=lm)
        
        print(f"DSPy initialized (model={model_name}, threads=1, progress=True)", flush=True)
        logger.info(f"DSPy configured with model: {model_name}")
        return True
        
    except Exception as e:
        logger.error(f"Failed to initialize DSPy: {e}")
        logger.exception(e)  # Full traceback for debugging
        return False
