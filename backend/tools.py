import os
import wikipedia
import numexpr as ne
from typing import Dict, Any
from tavily import TavilyClient
from dotenv import load_dotenv

load_dotenv()


TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")

# --- Tavily search ---

def search_tavily(query: str) -> Dict[str, Any]:
    if not TAVILY_API_KEY:
        return {"error": "Missing TAVILY_API_KEY"}
    client = TavilyClient(api_key=TAVILY_API_KEY)
    res = client.search(query=query, include_answer=True, max_results=5)
    # Keep only the essentials to reduce payload size
    return {
        "answer": res.get("answer"),
        "results": [
            {"title": r.get("title"), "url": r.get("url"), "content": r.get("content")[:500]}
            for r in res.get("results", [])
        ],
    }


# --- Wikipedia summary ---

def wiki_summary(topic: str, sentences: int = 3) -> Dict[str, Any]:
    try:
        summary = wikipedia.summary(topic, sentences=sentences, auto_suggest=True, redirect=True)
        page = wikipedia.page(topic, auto_suggest=True, redirect=True)
        return {"summary": summary, "url": page.url, "title": page.title}
    except wikipedia.DisambiguationError as e:
        return {"error": "Disambiguation", "options": e.options[:10]}
    except Exception as e:
        return {"error": str(e)}
    


# --- Calculator ---

SAFE_SYMBOLS = {"%": "/100"}

def calculator(expression: str) -> Dict[str, Any]:
    # Tiny sanitation: replace percentage sign with /100 to help expressions like "42% of 100"
    expr = expression
    for k, v in SAFE_SYMBOLS.items():
        expr = expr.replace(k, v)
    try:
        val = float(ne.evaluate(expr))
        return {"result": val}
    except Exception as e:
        return {"error": f"Could not evaluate: {e}"}