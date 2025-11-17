import pytest
import sys
import os

# Add src to path
sys.path.append('src')

from src.evaluation.ragas_evaluator import RAGASEvaluator
from src.evaluation.performance_metrics import PerformanceMetrics

class TestEvaluation:
    def test_ragas_evaluator_initialization(self):
        """Test RAGAS evaluator initialization"""
        evaluator = RAGASEvaluator()
        assert evaluator is not None
        assert len(evaluator.metrics) > 0
    
    def test_performance_metrics(self):
        """Test performance metrics recording"""
        metrics = PerformanceMetrics()
        
        # Record some metrics
        metrics.record_query_metrics(
            query="Test query",
            processing_time=1.5,
            context_used=3,
            success=True
        )
        
        # Check summary
        summary = metrics.get_performance_summary()
        assert summary['total_queries'] == 1
        assert summary['success_rate'] == 1.0
        
        # Check recent queries
        recent = metrics.get_recent_queries()
        assert len(recent) == 1
        assert recent[0]['query'] == "Test query"

if __name__ == "__main__":
    pytest.main([__file__])