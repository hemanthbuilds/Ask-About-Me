"""
Loads the resume PDF, chunks it, and builds:
  - a FAISS vector store (semantic search)
  - a BM25 retriever (keyword search)
"""

from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever

DATA_DIR = Path(__file__).parent.parent / "data"
PDF_PATH = DATA_DIR / "Hemanth_Jammigumpala_AIE.pdf"


def build_indexes(pdf_path: str | None = None, top_k: int = 5):
    """
    Parse the resume PDF, chunk it, return (faiss_retriever, bm25_retriever).
    """
    path = str(pdf_path or PDF_PATH)

    loader = PyPDFLoader(path)
    pages = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=64)
    chunks = splitter.split_documents(pages)

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    faiss_store = FAISS.from_documents(chunks, embeddings)
    faiss_retriever = faiss_store.as_retriever(search_kwargs={"k": top_k})

    bm25_retriever = BM25Retriever.from_documents(chunks)
    bm25_retriever.k = top_k

    return faiss_retriever, bm25_retriever
