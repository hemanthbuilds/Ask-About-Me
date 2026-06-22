"""
Hybrid retriever: combines BM25 (keyword) + FAISS (semantic) using
LangChain's EnsembleRetriever with equal weighting.
"""

from langchain_classic.retrievers import EnsembleRetriever


def build_hybrid_retriever(faiss_retriever, bm25_retriever) -> EnsembleRetriever:
    return EnsembleRetriever(
        retrievers=[bm25_retriever, faiss_retriever],
        weights=[0.5, 0.5],
    )
