from typing import List, Dict, Any
from ..retrieval.query_analyzer import QueryAnalyzer
from ..retrieval.hybrid_retriever import HybridRetriever
from .response_generator import ResponseGenerator

class ConditionalEngine:
    def __init__(self):
        self.query_analyzer = QueryAnalyzer()
        self.retriever = HybridRetriever()
        self.generator = ResponseGenerator()
    
    def process_query(self, query: str) -> Dict[str, Any]:
        """Main CAG pipeline - conditionally routes queries"""
        
        # Step 1: Analyze query
        query_analysis = self.query_analyzer.analyze_query(query)
        
        # Step 2: Retrieve context based on analysis
        retrieval_strategy = query_analysis["processing_strategy"]
        context_docs = self.retriever.retrieve(
            query, 
            top_k=retrieval_strategy["max_chunks"]
        )
        
        context_texts = [doc['content'] for doc in context_docs]
        
        # Step 3: Generate response based on analysis
        response = self.generator.generate_response(
            query, 
            context_texts, 
            query_analysis
        )
        
        # Step 4: Compile final response
        return {
            "query": query,
            "answer": response["answer"],
            "query_analysis": query_analysis,
            "retrieved_context": context_docs,
            "processing_strategy": retrieval_strategy,
            "context_used": len(context_texts),
            "success": not response.get("error", False)
        }
    
    def multi_hop_reasoning(self, query: str) -> Dict[str, Any]:
        """Handle complex multi-hop queries"""
        # This is a simplified implementation
        query_analysis = self.query_analyzer.analyze_query(query)
        
        if not query_analysis["requires_multi_hop"]:
            return self.process_query(query)
        
        # For multi-hop, perform multiple retrievals
        # This is a simplified version - real implementation would be more sophisticated
        context_docs = []
        
        # First retrieval
        first_pass = self.retriever.retrieve(query, top_k=3)
        context_docs.extend(first_pass)
        
        # If we have context, try to refine the query
        if context_docs:
            refined_query = f"Based on: {context_docs[0]['content'][:200]}... {query}"
            second_pass = self.retriever.retrieve(refined_query, top_k=2)
            context_docs.extend(second_pass)
        
        context_texts = [doc['content'] for doc in context_docs]
        
        # Generate response
        response = self.generator.generate_response(
            query, 
            context_texts, 
            query_analysis
        )
        
        return {
            "query": query,
            "answer": response["answer"],
            "query_analysis": query_analysis,
            "retrieved_context": context_docs,
            "processing_strategy": "multi_hop",
            "context_used": len(context_texts),
            "success": not response.get("error", False),
            "note": "Multi-hop reasoning applied"
        }