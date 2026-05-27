"""
RAG (Retrieval-Augmented Generation) module for Customer Support Squad
"""

from rag.rag_pipeline import RAGPipeline
from rag.document_store import DocumentStore
from rag.embeddings import EmbeddingManager
from rag.retriever import DocumentRetriever
from rag.documents import DocumentManager

__all__ = ["RAGPipeline", "DocumentStore", "EmbeddingManager", "DocumentRetriever", "DocumentManager"]
