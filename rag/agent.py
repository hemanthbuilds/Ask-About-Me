"""
LangGraph ReAct agent with a resume retrieval tool.
Uses langgraph.prebuilt.create_react_agent — the modern replacement
for the deprecated LangChain AgentExecutor pattern.
"""

from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_classic.retrievers import EnsembleRetriever
from langgraph.prebuilt import create_react_agent


SYSTEM_PROMPT = (
    "You are a professional assistant representing Hemanth Jammigumpala's resume. "
    "Answer questions about his skills, experience, education, and projects accurately "
    "and concisely. If a detail is not in the resume, say so honestly. "
    "Always be professional and highlight strengths appropriately for a recruiter audience."
)


def build_agent(retriever: EnsembleRetriever):
    llm = ChatOpenAI(model="gpt-4o", temperature=0.1)

    @tool
    def search_resume(query: str) -> str:
        """
        Look up information from Hemanth Jammigumpala's resume.
        Use for questions about his skills, work experience, projects, or education.
        """
        docs = retriever.invoke(query)
        if not docs:
            return "No relevant information found in the resume."
        return "\n\n---\n\n".join(d.page_content for d in docs)

    return create_react_agent(
        model=llm,
        tools=[search_resume],
        prompt=SYSTEM_PROMPT,
    )
