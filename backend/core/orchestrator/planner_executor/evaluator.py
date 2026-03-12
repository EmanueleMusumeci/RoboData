from typing import Dict, Any, Optional
from .base import Evaluator, PEEContext

class DefaultEvaluator(Evaluator):
    """
    Default implementation of the Evaluator.
    Decides whether to finish, continue, or fail.
    """
    
    async def evaluate(self, context: PEEContext) -> Dict[str, Any]:
        context.log("Evaluating progress...")
        
        # 1. Gather context
        memory_context = context.memory.read(max_characters=6000)
        graph_data = await context.knowledge_graph.to_readable_format()
        
        system_msg = """You are a Quality Assurance Specialist for a Knowledge Graph Agent.
Your task is to evaluate the current state of knowledge and decide if the USER QUERY can be answered.

CRITICAL RULES:
1. "PRODUCE_ANSWER": Use this ONLY if the local graph data explicitly contains the answer or enough connections to derive it.
2. "CONTINUE": Use this if key information is still missing from the local graph, but could be found via more tools.
3. "FAIL": Use this if you have tried multiple search strategies and clearly the information is not available in the database or web.

OUTPUT FORMAT:
If finishing, end with "PRODUCE_ANSWER" and then the final answer.
Your final answer MUST be structured as a sequence of SENTENCE / SUPPORT SET pairs, where each SUPPORT SET cites specific node IDs or edge triples from the local graph.

EXAMPLE:
PRODUCE_ANSWER
SENTENCE 1: London is the capital of the UK.
SUPPORT SET 001: (Q84, P36, Q145)

FINAL ANSWER: London is the capital of the United Kingdom.
If continuing, end with "CONTINUE: Explanation of what is missing".
If failing, end with "FAIL: Explanation of why".
"""

        user_msg = f"""QUERY: {context.blackboard.get('query', 'Unknown')}
CURRENT GRAPH STATE:
{graph_data}

RECENT MEMORY:
{memory_context}

What is your evaluation?"""

        response = await context.query_llm(
            [{"role": "system", "content": system_msg}, {"role": "user", "content": user_msg}],
            operation_type="evaluation"
        )
        
        content = response.content.strip()
        
        if "PRODUCE_ANSWER" in content:
            answer = content.split("PRODUCE_ANSWER")[1].strip()
            if "ANSWER:" in answer:
                answer = answer.split("ANSWER:")[1].strip()
            return {
                "status": "complete",
                "answer": answer,
                "reason": "Sufficient data found in graph."
            }
        elif "FAIL" in content:
            reason = content.split("FAIL:")[1].strip() if "FAIL:" in content else "Unknown failure"
            return {
                "status": "fail",
                "answer": f"I'm sorry, I couldn't find the answer. {reason}",
                "reason": reason
            }
        else:
            reason = content.split("CONTINUE:")[1].strip() if "CONTINUE:" in content else "More exploration needed."
            return {
                "status": "continue",
                "answer": None,
                "reason": reason
            }
