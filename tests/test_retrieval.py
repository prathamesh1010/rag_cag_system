import pytest
import sys
import os

# Add src to path
sys.path.append('src')

from src.retrieval.vector_store import VectorStore
from src.retrieval.query_analyzer import QueryAnalyzer
from src.retrieval.hybrid_retriever import HybridRetriever

class TestRetrieval:
    def test_query_analyzer_initialization(self):
        """Test query analyzer initialization"""
        analyzer = QueryAnalyzer()
        assert analyzer is not None
    
    def test_query_analysis(self):
        """Test query analysis functionality"""
        analyzer = QueryAnalyzer()
        
        # Test factual query
        result = analyzer.analyze_query("What is machine learning?")
        assert result['query_type'] == 'factual'
        assert 'processing_strategy' in result
        
        # Test analytical query
        result = analyzer.analyze_query("Compare machine learning and deep learning")
        assert result['query_type'] == 'comparative'
    
    def test_vector_store_initialization(self):
        """Test vector store initialization"""
        vector_store = VectorStore()
        assert vector_store is not None
        
        # Test collection stats
        stats = vector_store.get_collection_stats()
        assert 'count' in stats
    
    def test_hybrid_retriever_initialization(self):
        """Test hybrid retriever initialization"""
        retriever = HybridRetriever()
        assert retriever is not None

if __name__ == "__main__":
    pytest.main([__file__])