
from typing import Dict, Any, List, Optional
try:
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, AutoProcessor
except ImportError:
    torch = None
    AutoTokenizer = None
    AutoModelForCausalLM = None
    AutoProcessor = None

import json
import logging
import re

from .agent import BaseAgent, LLMMessage, LLMResponse, Query
from .openai import OpenAIAgent
from ..toolbox.toolbox import Toolbox

logger = logging.getLogger(__name__)

class FunctionGemmaAgent(BaseAgent):
    """
    Agent that uses a local function-calling model (e.g. FunctionGemma) for specific calls,
    but falls back to OpenAI for other models (e.g. GPT-4o for metacognition).
    """
    
    def __init__(self, toolbox: Optional[Toolbox] = None, model: str = "google/gemma-2-2b-it"):
        super().__init__(toolbox)
        self.local_model_name = model
        self.openai_agent = OpenAIAgent(toolbox=toolbox)
        
        # Check if this is a specialized FunctionGemma model
        self.is_function_gemma = "functiongemma" in self.local_model_name.lower()
        
        print(f"Loading local model: {self.local_model_name}...")
        try:
            if self.is_function_gemma:
                self.processor = AutoProcessor.from_pretrained(self.local_model_name, device_map="auto")
                self.tokenizer = self.processor # Alias for compatibility if needed, or remove
            else:
                self.tokenizer = AutoTokenizer.from_pretrained(self.local_model_name)
                
            self.llm = AutoModelForCausalLM.from_pretrained(
                self.local_model_name,
                device_map="auto",
                torch_dtype=torch.bfloat16,
            )
            
            # Silence warnings about top_p/top_k when do_sample=False
            if hasattr(self.llm, "generation_config"):
                self.llm.generation_config.top_p = None
                self.llm.generation_config.top_k = None
                
            print("Model loaded successfully.")
        except Exception as e:
            print(f"Error loading model {self.local_model_name}: {e}")
            raise

    async def query_llm(self, messages: List[LLMMessage], tools: Optional[List[Dict]] = None, 
                        model: Optional[str] = None, **kwargs) -> LLMResponse:
        """Send messages to the local model or fallback to OpenAI."""
        
        target_model = model or self.local_model_name
        
        # If the requested model is NOT the local one (and not None implying default), use OpenAI
        if model is not None and model != self.local_model_name:
            return await self.openai_agent.query_llm(messages, tools, model=model, **kwargs)
            
        # Otherwise use local model
        
        # Format messages
        chat = []
        is_specialized = self.is_function_gemma # Renamed for clarity in this block
        tools_injected = False # Flag to ensure tools are injected only once
        
        for msg in messages:
            if isinstance(msg, dict):
                role = msg.get("role")
                content = msg.get("content")
                tool_calls = msg.get("tool_calls")
                tool_call_id = msg.get("tool_call_id")
            else: # Assume LLMMessage object
                role = msg.role
                content = msg.content
                tool_calls = msg.tool_calls
                tool_call_id = msg.tool_call_id
                
            if content is None and not tool_calls: # Skip messages with no content or tool_calls
                continue
                
            # Map roles for FunctionGemma
            if role == "system":
                # Map system to developer for functiongemma
                role = "developer" if is_specialized else "user"
                # Add tool calling instructions to system prompt for FunctionGemma
                if is_specialized and tools:
                    instruction = "You are a model that can do function calling with the following functions."
                    if content:
                        content = f"{content}\n\n{instruction}"
                    else:
                        content = instruction
                

            if role == "tool":
                chat.append({"role": "tool", "content": content, "tool_call_id": tool_call_id})
            elif role == "assistant":
                if tool_calls:
                     chat.append({"role": "model", "tool_calls": tool_calls})
                else:
                    chat.append({"role": "model", "content": content})
            else: # user or developer (which was system)
                chat.append({"role": role, "content": content})

        try:
            # Apply chat template
            if self.is_function_gemma:
                prompt_input = self.processor.apply_chat_template(
                    chat, 
                    tools=tools, 
                    add_generation_prompt=True, 
                    return_tensors="pt",
                    return_dict=True
                )
            else:
                try:
                    # Use the tokenizer's chat template with tools
                    # This relies on the template correctly formatting tools for FunctionGemma
                    prompt_input = self.tokenizer.apply_chat_template(
                        chat, 
                        tools=tools, 
                        add_generation_prompt=True, 
                        return_tensors="pt",
                        return_dict=True
                    )
                except Exception as template_err:
                     logger.warning(f"Apply chat template failed with tools/structure, retrying plain: {template_err}")
                     prompt_input = self.tokenizer.apply_chat_template(
                        chat, 
                        add_generation_prompt=True, 
                        return_tensors="pt",
                        return_dict=True
                    )
            
            inputs = {k: v.to(self.llm.device) for k, v in prompt_input.items()}
            
            # Generate
            # FunctionGemma strongly recommends specific generation params if needed, but defaults are usually okay
            # Ensure pad_token_id is set
            pad_token_id = self.processor.eos_token_id if self.is_function_gemma else self.tokenizer.eos_token_id
            
            # Determine generation parameters
            temperature = kwargs.get("temperature", 0.0)
            do_sample = temperature > 0.0
            
            gen_kwargs = {
                "max_new_tokens": kwargs.get("max_tokens", 512),
                "pad_token_id": pad_token_id,
                "do_sample": do_sample
            }
            
            if do_sample:
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = kwargs.get("top_p", 0.9) # Default top_p if sampling
                if "top_k" in kwargs:
                    gen_kwargs["top_k"] = kwargs["top_k"]
            
            outputs = self.llm.generate(
                **inputs,
                **gen_kwargs
            )
            
            # Decode
            generated_ids = outputs[0][inputs['input_ids'].shape[1]:]
            if self.is_function_gemma:
                 response_text = self.processor.decode(generated_ids, skip_special_tokens=True)
            else:
                 response_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
            
            tool_calls = self._parse_tool_calls(response_text)
            
            # Validate tool calls against available tools if tools were provided
            validated_tool_calls = []
            final_content = response_text
            
            if tool_calls is not None:
                print(f"[DEBUG] Raw parsed tool calls: {[t['function']['name'] for t in tool_calls]}")
            
            if tool_calls and tools:
                available_tool_names = {t["function"]["name"] for t in tools}
                print(f"[DEBUG] Available tools: {available_tool_names}")
                
                for tc in tool_calls:
                    name = tc["function"]["name"]
                    if name in available_tool_names:
                        validated_tool_calls.append(tc)
                    else:
                        # If the "tool" name matches our expected decision strings, treat it as content
                        # Common decision strings in orchestrator
                        if name in ["LOCAL_GRAPH_EXPLORATION", "EVAL_LOCAL_DATA", "REMOTE_GRAPH_EXPLORATION", "EVAL_REMOTE_DATA"]:
                            final_content = name # Override content with the decision
                        else:
                            logger.warning(f"Ignored invalid tool call: {name}")
                
                print(f"[DEBUG] Validated tool calls: {[t['function']['name'] for t in validated_tool_calls]}")

            return LLMResponse(
                content=final_content if not validated_tool_calls else "",
                tool_calls=validated_tool_calls if validated_tool_calls else None,
                usage=None
            )
            
        except Exception as e:
            logger.error(f"Error in query_llm (local): {e}")
            return LLMResponse(content=f"Error: {e}")

    def _generate_function_gemma_tool_definitions(self, tools: List[Dict]) -> str:
        """Generate tool definitions string for FunctionGemma prompt."""
        # FunctionGemma expects a specific format often based on TypeScript-like signatures or JSON schema
        # documentation suggests providing the function definitions.
        # Let's formatting as a JSON block which is standard for many function calling fine-tunes
        # or check usage documentation.
        # Docs say: "The developer role is used to provide function definitions"
        # We will provide clean JSON schema.
        
        return f"You are a helpful assistant with access to the following functions. Use them if required. \n\nIMPORTANT: When calling a function, you MUST provide the arguments in JSON format immediately following the function name. \nExample: <start_function_call>call: get_node {{\"name\": \"Inception\"}}\n\nAvailable tools:\n{json.dumps(tools, indent=2)}"


    def _parse_tool_calls(self, text: str) -> Optional[List[Dict]]:
        """Parse tool calls from the generated text."""
        # Heuristic parsing for FunctionGemma / JSON outputs
        
        # Clean text
        text = text.strip()
        
        # 1. Regex for Markdown JSON block
        json_block_pattern = r"```(?:json)?\s*(\{.*?\})\s*```"
        match = re.search(json_block_pattern, text, re.DOTALL)
        if match:
             try:
                 data = json.loads(match.group(1))
                 if self._is_valid_tool_call(data):
                     return [self._format_tool_call(data, text)]
             except:
                 pass

        # 2. Regex for raw JSON object if it looks like a tool call
        try:
            if text.startswith("{") and text.endswith("}"):
                data = json.loads(text)
                if self._is_valid_tool_call(data):
                     return [self._format_tool_call(data, text)]
        except:
             pass
             
        # 3. <function_call> tag (common in some formats)
        start_tag = "<function_call>"
        end_tag = "</function_call>" 
        if start_tag in text:
            start_idx = text.find(start_tag) + len(start_tag)
            end_idx = text.find(end_tag)
            if end_idx == -1: end_idx = len(text)
            json_str = text[start_idx:end_idx].strip()
            try:
                data = json.loads(json_str)
                if self._is_valid_tool_call(data):
                     return [self._format_tool_call(data, text)]
            except:
                pass
        
        # 4. FunctionGemma specific format handling (<start_function_call>call: name args)
        # Example: <start_function_call>call: get_node
        # 4. FunctionGemma specific format handling (native template output)
        # Format: <start_function_call>call:func_name{key:<escape>value<escape>}<end_function_call>
        # Use simple non-greedy regex to capture the full block
        # call_pattern = r"<start_function_call>call:(\w+)(.*?)(?:<end_function_call>|$)"
        # Note: sometimes end tag might be missing or different, but start tag is reliable.
        # Let's use the one that worked in debug_parser_v3.py
        
        call_pattern = r"<start_function_call>call:(\w+)(.*?)(?:<end_function_call>|$)"
        
        tool_calls = []
        for match in re.finditer(call_pattern, text, re.DOTALL):
            name = match.group(1)
            args_raw = match.group(2)
            
            # Parse arguments from the specific format {key:<escape>value<escape>}
            parsed_args = {}
            if args_raw:
                inner = args_raw.strip()
                # Remove outer braces
                if inner.startswith("{") and inner.endswith("}"):
                    inner = inner[1:-1]
                
                # Regex for key:<escape>val<escape>
                # We use finditer to handle multiple args
                arg_pattern = r"(\w+):<escape>(.*?)<escape>"
                for arg_match in re.finditer(arg_pattern, inner):
                    key = arg_match.group(1)
                    val = arg_match.group(2)
                    parsed_args[key] = val
            
            tool_calls.append({
                "id": "call_fg_" + str(hash(text+name))[:8],
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(parsed_args)
                }
            })
            
        if tool_calls:
            return tool_calls
            
        # Fallback to old regex if the new one didn't match (e.g. if format varies)
        # ... or just return None if we are confident the native template forces this format.
        # For robustness, let's keep a fallback check for JSON-like args if the native parser found nothing
        # but only if we see <start_function_call>
        
        return None
            
        return None
        
    def _is_valid_tool_call(self, data: Any) -> bool:
        """Check if parsed data looks like a tool call."""
        return isinstance(data, dict) and "name" in data and "arguments" in data

    def _format_tool_call(self, data: Dict, text_source: str) -> Dict:
        """Format data into standard tool call structure."""
        return {
             "id": "call_local_" + str(hash(text_source))[:8],
             "type": "function",
             "function": {
                 "name": data["name"],
                 "arguments": json.dumps(data["arguments"]) if isinstance(data["arguments"], dict) else data["arguments"]
             }
         }

    async def process_query(self, query: Query) -> Dict:
        """Process a natural language query using the local model (first step of agent loop)."""
        self.add_message("user", query.text)
        tools = self.toolbox.get_openai_tools() if self.toolbox else None
        
        # Uses local_model_name by default because model=None
        response = await self.query_llm(self.conversation_history, tools)
        
        if response.tool_calls:
            self.add_message("assistant", response.content, tool_calls=response.tool_calls)
            
            results = []
            for tc in response.tool_calls:
                name = tc['function']['name'] # type: ignore
                try:
                    args = json.loads(tc['function']['arguments']) # type: ignore
                    result = await self.toolbox.execute_tool(name, **args) # type: ignore
                    
                    self.add_message("tool", json.dumps(result), tool_call_id=tc['id']) # type: ignore
                    results.append(result)
                except Exception as e:
                     self.add_message("tool", json.dumps({"error": str(e)}), tool_call_id=tc['id']) # type: ignore
            
            # Second turn
            final_resp = await self.query_llm(self.conversation_history)
            self.add_message("assistant", final_resp.content)
            return {"response": final_resp.content, "tool_calls_executed": len(results)}
            
        else:
            self.add_message("assistant", response.content)
            return {"response": response.content}
