import os
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from rag.ingest import build_indexes
from rag.retriever import build_hybrid_retriever
from rag.agent import build_agent

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Chat with Hemanth's Resume",
    page_icon="📄",
    layout="centered",
)

st.title("📄 Chat with Hemanth's Resume")
st.caption("Ask me anything about Hemanth Jammigumpala's experience, skills, and projects.")

# ── Validate API key ──────────────────────────────────────────────────────────
api_key = os.getenv("OPENAI_API_KEY") or st.secrets.get("OPENAI_API_KEY", "")
if not api_key:
    st.error("OPENAI_API_KEY is not set. Add it to your .env file or Streamlit secrets.")
    st.stop()
os.environ["OPENAI_API_KEY"] = api_key

# ── Build indexes once per session (cached) ───────────────────────────────────
@st.cache_resource(show_spinner="Indexing resume — this takes ~15 seconds on first load...")
def load_pipeline():
    vector_index, bm25_retriever = build_indexes()
    hybrid_retriever = build_hybrid_retriever(vector_index, bm25_retriever)
    agent = build_agent(hybrid_retriever)
    return agent

agent_executor = load_pipeline()

# ── Chat history ──────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hi! I'm Hemanth's resume assistant. "
                "Ask me about his skills, work experience, projects, or education."
            ),
        }
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ── User input ────────────────────────────────────────────────────────────────
if prompt := st.chat_input("e.g. What ML frameworks does Hemanth know?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                result = agent_executor.invoke({"messages": [("human", prompt)]})
                answer = result["messages"][-1].content
            except Exception as e:
                answer = f"An error occurred: {e}"
        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("About")
    st.markdown(
        "This assistant uses **hybrid retrieval** (BM25 + semantic search via FAISS) "
        "combined with a **LangChain ReAct agent** and **LlamaIndex** to answer "
        "questions about Hemanth's resume.\n\n"
        "**Try asking:**\n"
        "- What is Hemanth's work experience?\n"
        "- What AI/ML skills does he have?\n"
        "- Tell me about his projects.\n"
        "- What is his educational background?\n"
        "- Is he experienced with LLMs?"
    )
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()
