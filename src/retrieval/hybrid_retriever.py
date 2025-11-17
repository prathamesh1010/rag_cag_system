from typing import List, Dict, Any
from .vector_store import VectorStore
from .query_analyzer import QueryAnalyzer
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class HybridRetriever:
    def __init__(self):
        self.vector_store = VectorStore()
        self.query_analyzer = QueryAnalyzer()
        self.tfidf_vectorizer = TfidfVectorizer(stop_words='english')
        self.documents_cache = []
    
    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Hybrid retrieval combining vector and keyword search"""
        # Analyze query first
        query_analysis = self.query_analyzer.analyze_query(query)
        strategy = query_analysis["processing_strategy"]
        
        # Get vector search results
        vector_results = self.vector_store.search(query, top_k=top_k)
        
        # Get keyword search results (if we have cached documents)
        keyword_results = self._keyword_search(query, top_k=top_k)
        
        # Combine results using reciprocal rank fusion
        combined_results = self._reciprocal_rank_fusion(
            vector_results, 
            keyword_results,
            strategy["retrieval_weight"]
        )
        
        return combined_results[:strategy["max_chunks"]]
    
    def _keyword_search(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """Simple keyword-based search using TF-IDF"""
        if not self.documents_cache:
            return []
        
        # Fit TF-IDF on all documents
        all_texts = [doc['content'] for doc in self.documents_cache]
        try:
            tfidf_matrix = self.tfidf_vectorizer.fit_transform(all_texts)
            query_vec = self.tfidf_vectorizer.transform([query])
            
            # Calculate similarities
            similarities = cosine_similarity(query_vec, tfidf_matrix).flatten()
            
            # Get top k results
            top_indices = similarities.argsort()[-top_k:][::-1]
            results = []
            
            for idx in top_indices:
                if similarities[idx] > 0.1:  # threshold
                    original_doc = self.documents_cache[idx]
                    results.append({
                        'content': original_doc['content'],
                        'metadata': original_doc.get('metadata', {}),
                        'distance': 1 - similarities[idx],  # convert to distance
                        'id': f"keyword_{idx}"
                    })
            
            return results
        except Exception as e:
            print(f"Keyword search error: {e}")
            return []
    
    def _reciprocal_rank_fusion(self, list1: List, list2: List, alpha: float = 0.5) -> List:
        """Combine results from different retrieval methods"""
        combined = {}
        
        # Score first list
        for rank, doc in enumerate(list1):
            doc_id = doc['id']
            score = alpha * (1 / (rank + 1))
            combined[doc_id] = {
                'doc': doc,
                'score': score
            }
        
        # Score second list
        for rank, doc in enumerate(list2):
            doc_id = doc['id']
            score = (1 - alpha) * (1 / (rank + 1))
            if doc_id in combined:
                combined[doc_id]['score'] += score
            else:
                combined[doc_id] = {
                    'doc': doc,
                    'score': score
                }
        
        # Sort by combined score
        sorted_results = sorted(
            combined.values(), 
            key=lambda x: x['score'], 
            reverse=True
        )
        
        return [item['doc'] for item in sorted_results]
    
    def cache_documents(self, documents: List[Dict[str, Any]]) -> None:
        """Cache documents for keyword search"""
        self.documents_cache = documents