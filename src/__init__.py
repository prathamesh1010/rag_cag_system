"""
Enterprise RAG + CAG System
A production-ready retrieval augmented generation system with conditional answer generation.
"""

__version__ = "1.0.0"
__author__ = "Enterprise AI Team"

from .document_processing import DocumentProcessor, ChunkingFactory
from .retrieval import VectorStore, HybridRetriever, QueryAnalyzer
from .generation import ResponseGenerator, ConditionalEngine
# from .evaluation import RAGASEvaluator  # Temporarily disabled due to dependency issues

__all__ = [
    "DocumentProcessor",
    "ChunkingFactory", 
    "VectorStore",
    "HybridRetriever",
    "QueryAnalyzer",
    "ResponseGenerator",
    "ConditionalEngine",
    # "RAGASEvaluator"
]