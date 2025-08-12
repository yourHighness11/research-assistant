import os
import json
from typing import Dict, Any
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_community.utilities import WikipediaAPIWrapper
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate
from langchain.tools import tool

load_dotenv()

MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
if not os.getenv("OPENAI_API_KEY"):
    raise RuntimeError("OPENAI_API_KEY is not set. Add it to your environment or .env file.")

# --- Tools -------------------------------------------------------------
# 1) Tavily search (returns brief results list)
tavily = TavilySearchResults(max_results=5)

# 2) Wikipedia summary (use utility + simple wrapper)
wikipedia = WikipediaAPIWrapper(lang="en", top_k_results=1, doc_content_chars_max=2000)

@tool("wiki_summary", return_direct=False)
def wiki_summary(topic: str, sentences: int = 3) -> str:
    """Get a concise Wikipedia summary and URL for a topic."""
    try:
        page = wikipedia.run(topic)
        # WikipediaAPIWrapper returns a string; we just truncate to 'sentences' approx by periods
        parts = [p.strip() for p in page.split(". ") if p.strip()]
        summary = ". ".join(parts[:sentences])
        return summary
    except Exception as e:
        return f"Error: {e}"

# 3) Calculator via numexpr
import numexpr as ne
@tool("calculator", return_direct=False)
def calculator(expression: str) -> str:
    """Safely evaluate a numeric expression, e.g., (125.3-98.1)/98.1*100 for YOY%."""
    expr = expression.replace("%", "/100")
    try:
        val = float(ne.evaluate(expr))
        return json.dumps({"result": val})
    except Exception as e:
        return json.dumps({"error": f"Could not evaluate: {e}"})

TOOLS = [tavily, wiki_summary, calculator]

# --- Prompt ------------------------------------------------------------
system = (
    "You are a careful research assistant. Use tools when helpful. "
    "When comparing company earnings across years, cite sources from Tavily/Wikipedia and compute YOY % explicitly using the calculator. "
    "Return concise, bullet-style answers with figures + dates."
)

prompt = ChatPromptTemplate.from_messages([
    ("system", system),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}"),
])

# --- LLM & Agent -------------------------------------------------------
llm = ChatOpenAI(model=MODEL, temperature=0)
agent = create_tool_calling_agent(llm, TOOLS, prompt)
executor = AgentExecutor(agent=agent, tools=TOOLS, verbose=False, handle_parsing_errors=True)

# --- Public function used by FastAPI ----------------------------------
def run_agent(question: str) -> Dict[str, Any]:
    result = executor.invoke({"input": question})
    # AgentExecutor returns {"output": ..., ...}; we don't automatically get per-step logs.
    # For learning, we can also run with return_intermediate_steps=True if you want traces.
    return {
        "answer": result.get("output", ""),
        "tool_calls": [],  # LangChain hides steps by default; can expose if needed
        "messages": None,
    }