import time
from typing import Dict, Any, List
from datetime import datetime

class PerformanceMetrics:
    def __init__(self):
        self.metrics_history = []
    
    def record_query_metrics(self, query: str, processing_time: float, 
                           context_used: int, success: bool) -> Dict[str, Any]:
        """Record metrics for a single query"""
        metrics = {
            'timestamp': datetime.now().isoformat(),
            'query': query,
            'processing_time_seconds': processing_time,
            'context_used': context_used,
            'success': success
        }
        
        self.metrics_history.append(metrics)
        return metrics
    
    def get_performance_summary(self) -> Dict[str, Any]:
        """Get overall performance summary"""
        if not self.metrics_history:
            return {}
        
        total_queries = len(self.metrics_history)
        successful_queries = sum(1 for m in self.metrics_history if m['success'])
        avg_processing_time = sum(m['processing_time_seconds'] for m in self.metrics_history) / total_queries
        avg_context_used = sum(m['context_used'] for m in self.metrics_history) / total_queries
        
        return {
            'total_queries': total_queries,
            'success_rate': successful_queries / total_queries,
            'avg_processing_time_seconds': avg_processing_time,
            'avg_context_used': avg_context_used,
            'last_updated': datetime.now().isoformat()
        }
    
    def get_recent_queries(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Get recent queries"""
        return self.metrics_history[-limit:]