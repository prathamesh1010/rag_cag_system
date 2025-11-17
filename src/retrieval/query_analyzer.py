from typing import Dict, Any, List
import re

class QueryAnalyzer:
    def __init__(self):
        self.query_types = {
            "factual": ["what is", "who is", "when did", "where is", "define"],
            "analytical": ["compare", "analyze", "advantages", "disadvantages", "pros and cons"],
            "procedural": ["how to", "steps to", "process for", "guide to"],
            "comparative": ["vs", "versus", "difference between", "similarities"],
            "creative": ["brainstorm", "ideas for", "create a", "design a"]
        }
    
    def analyze_query(self, query: str) -> Dict[str, Any]:
        """Analyze query to determine intent and processing strategy"""
        query_lower = query.lower()
        
        # Determine query type
        query_type = "factual"  # default
        for q_type, indicators in self.query_types.items():
            if any(indicator in query_lower for indicator in indicators):
                query_type = q_type
                break
        
        # Determine complexity
        complexity = self._assess_complexity(query)
        
        # Determine required processing
        processing_strategy = self._get_processing_strategy(query_type, complexity)
        
        return {
            "original_query": query,
            "query_type": query_type,
            "complexity": complexity,
            "processing_strategy": processing_strategy,
            "requires_multi_hop": self._requires_multi_hop(query),
            "expected_output_format": self._get_expected_format(query_type)
        }
    
    def _assess_complexity(self, query: str) -> str:
        """Assess query complexity"""
        word_count = len(query.split())
        has_comparison = any(word in query.lower() for word in ['compare', 'vs', 'difference'])
        has_multiple_concepts = len(re.findall(r'\b(and|or|versus)\b', query.lower())) > 0
        
        if has_comparison or (word_count > 8 and has_multiple_concepts):
            return "high"
        elif word_count > 5:
            return "medium"
        else:
            return "low"
    
    def _get_processing_strategy(self, query_type: str, complexity: str) -> Dict[str, Any]:
        """Determine processing strategy based on query type and complexity"""
        strategies = {
            "factual": {
                "retrieval_weight": 0.8,
                "generation_weight": 0.2,
                "max_chunks": 3
            },
            "analytical": {
                "retrieval_weight": 0.6,
                "generation_weight": 0.4,
                "max_chunks": 5
            },
            "comparative": {
                "retrieval_weight": 0.7,
                "generation_weight": 0.3,
                "max_chunks": 6
            },
            "creative": {
                "retrieval_weight": 0.3,
                "generation_weight": 0.7,
                "max_chunks": 2
            }
        }
        
        base_strategy = strategies.get(query_type, strategies["factual"])
        
        # Adjust based on complexity
        if complexity == "high":
            base_strategy["max_chunks"] += 2
            base_strategy["retrieval_weight"] += 0.1
        elif complexity == "low":
            base_strategy["max_chunks"] = max(2, base_strategy["max_chunks"] - 1)
        
        return base_strategy
    
    def _requires_multi_hop(self, query: str) -> bool:
        """Check if query requires multi-hop reasoning"""
        multi_hop_indicators = [
            "first", "then", "after that", "based on", "using the previous",
            "step by step", "multiple"
        ]
        return any(indicator in query.lower() for indicator in multi_hop_indicators)
    
    def _get_expected_format(self, query_type: str) -> str:
        """Determine expected output format"""
        formats = {
            "factual": "concise_answer",
            "analytical": "structured_analysis",
            "comparative": "comparison_table",
            "procedural": "step_by_step",
            "creative": "bulleted_list"
        }
        return formats.get(query_type, "concise_answer")