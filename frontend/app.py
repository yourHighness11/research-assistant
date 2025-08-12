import os
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000/ask")

st.set_page_config(
    page_title="Multi‑Tool Research Assistant",
    layout="wide",
)

st.title("🔎 Multi‑Tool Research Assistant")
with st.expander("ℹ️ What this does"):
    st.write("""
    This demo sends your question to a FastAPI backend. The backend uses OpenAI's tool‑calling
    to decide when to call:
    - Tavily web search (fresh info)
    - Wikipedia summary (background)
    - A calculator (YOY %, sums)
    """)

# Sidebar for keys (optional)
with st.sidebar:
    st.header("Settings")
    st.text_input("Backend /ask URL", value=API_URL, key="api_url")
    st.caption("Defaults to http://127.0.0.1:8000/ask")

default_q = "Compare Nvidia’s 2024 & 2025 earnings"
q = st.text_input("Your question", value=default_q, placeholder="Ask anything researchy…")
if st.button("Run analysis", type="primary"):
    if not q.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Thinking with tools…"):
            try:
                r = requests.post(st.session_state.get("api_url", API_URL), json={"question": q}, timeout=90)
                r.raise_for_status()
                data = r.json()
            except Exception as e:
                st.error(f"Request failed: {e}")
            else:
                st.subheader("Answer")
                st.write(data.get("answer", "(no answer)"))

                st.subheader("Tool calls")
                calls = data.get("tool_calls", [])
                if not calls:
                    st.write("(No tools used)")
                for i, c in enumerate(calls, 1):
                    with st.expander(f"{i}. {c['name']}"):
                        st.code(c.get("args", {}), language="json")
                        st.code(c.get("output", {}), language="json")

                with st.expander("Raw chat (debug)"):
                    st.code(data.get("messages", []), language="json")