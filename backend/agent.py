import os
import json
from typing import List, Dict, Any
from openai import OpenAI
from dotenv import load_dotenv
from .tools import search_tavily, wiki_summary, calculator

load_dotenv()

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# Fail fast if no key
if not os.getenv("OPENAI_API_KEY"):
    raise RuntimeError("OPENAI_API_KEY is not set. Add it to your environment or .env file.")

client = OpenAI()

# Tool schemas for function calling
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_tavily",
            "description": "Search the web with Tavily to find recent facts and links.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "wiki_summary",
            "description": "Get a concise Wikipedia summary and canonical URL for a topic.",
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string"},
                    "sentences": {"type": "integer", "default": 3},
                },
                "required": ["topic"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate a simple numeric expression to compute growth rates, sums, etc.",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"],
            },
        },
    },
]

# Router from tool name -> python function
PY_TOOLS = {
    "search_tavily": search_tavily,
    "wiki_summary": wiki_summary,
    "calculator": calculator,
}


def run_agent(question: str) -> Dict[str, Any]:
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": (
            "You are a research assistant. Use tools when helpful. "
            "When comparing company earnings across years, pull sources and calculate YOY % explicitly."
        )},
        {"role": "user", "content": question},
    ]

    tool_logs: List[Dict[str, Any]] = []

    for _ in range(6):  # small loop to satisfy 2-3 tool calls
        resp = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
        )
        msg = resp.choices[0].message

        if msg.tool_calls:
            # IMPORTANT: first append the assistant message that contains tool_calls
            assistant_entry = {
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {
                            "name": c.function.name,
                            "arguments": c.function.arguments,
                        },
                    }
                    for c in msg.tool_calls
                ],
            }
            messages.append(assistant_entry)

            # Now execute each tool and append corresponding tool results
            for call in msg.tool_calls:
                name = call.function.name
                try:
                    args = json.loads(call.function.arguments or "{}")
                except Exception:
                    args = {}
                tool_fn = PY_TOOLS.get(name)
                output = tool_fn(**args) if tool_fn else {"error": f"Unknown tool: {name}"}
                tool_logs.append({"name": name, "args": args, "output": output})
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "name": name,
                    "content": json.dumps(output),
                })
            continue

        # No tool calls -> final answer
        final = msg.content or ""
        return {"answer": final, "tool_calls": tool_logs, "messages": messages}

    # Fallback if loop exhausted
    return {"answer": "I ran out of steps. Try rephrasing the question.", "tool_calls": tool_logs, "messages": messages}