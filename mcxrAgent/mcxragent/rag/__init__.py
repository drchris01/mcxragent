"""RAG (Retrieval-Augmented Generation) module for MedRAX.

This module provides multimodal retrieval capabilities for medical case analysis,
supporting both text (medical reports) and image (X-ray) based similarity search.
"""

from .config import RAGConfig
from .embeddings import CLIPEmbeddingGenerator
from .vector_store import FAISSVectorStore
from .document_processor import MedicalCase, MetadataStore
from .retriever import RAGRetriever, RetrievalResult

__all__ = [
    "RAGConfig",
    "CLIPEmbeddingGenerator",
    "FAISSVectorStore",
    "MedicalCase",
    "MetadataStore",
    "RAGRetriever",
    "RetrievalResult",
]
