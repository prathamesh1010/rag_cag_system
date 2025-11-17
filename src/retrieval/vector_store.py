import faiss
import pickle
import os
from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List, Dict, Any
from src.utils.config import config

class VectorStore:
    def __init__(self):
        self.config = config.get_vector_store_config()
        self.embedding_model = SentenceTransformer(
            config.get_embedding_config()['model_name']
        )
        
        # Initialize FAISS index with correct dimension from config
        self.dimension = config.get_embedding_config()['model_dim']
        self.index = faiss.IndexFlatL2(self.dimension)
        self.documents = []
        self.metadatas = []
        self.ids = []
        
        # Try to load existing index
        self.persist_dir = self.config['persist_directory']
        os.makedirs(self.persist_dir, exist_ok=True)
        self.index_path = os.path.join(self.persist_dir, 'faiss_index.bin')
        self.metadata_path = os.path.join(self.persist_dir, 'metadata.pkl')
        
        self._load_index()
    
    def _load_index(self):
        """Load existing index and metadata if available"""
        try:
            if os.path.exists(self.index_path) and os.path.exists(self.metadata_path):
                self.index = faiss.read_index(self.index_path)
                with open(self.metadata_path, 'rb') as f:
                    data = pickle.load(f)
                    self.documents = data.get('documents', [])
                    self.metadatas = data.get('metadatas', [])
                    self.ids = data.get('ids', [])
        except Exception as e:
            print(f"Could not load existing index: {e}")
    
    def _save_index(self):
        """Save index and metadata to disk"""
        try:
            faiss.write_index(self.index, self.index_path)
            with open(self.metadata_path, 'wb') as f:
                pickle.dump({
                    'documents': self.documents,
                    'metadatas': self.metadatas,
                    'ids': self.ids
                }, f)
        except Exception as e:
            print(f"Could not save index: {e}")
    
    def add_documents(self, documents: List[Dict[str, Any]]) -> None:
        """Add documents to vector store"""
        if not documents:
            return
            
        texts = [doc['chunk_content'] for doc in documents]
        metadatas = [{
            'doc_id': doc['doc_id'],
            'chunk_id': doc['chunk_id'],
            'file_path': doc.get('file_path', ''),
            'file_type': doc.get('file_type', ''),
            'file_name': doc.get('file_name', '')
        } for doc in documents]
        
        ids = [f"doc_{i}_{hash(text)}" for i, text in enumerate(texts)]
        
        # Get embeddings
        embeddings = self.embedding_model.encode(texts)
        embeddings = np.array(embeddings).astype('float32')
        
        # Add to FAISS index
        self.index.add(embeddings)
        self.documents.extend(texts)
        self.metadatas.extend(metadatas)
        self.ids.extend(ids)
        
        # Save to disk
        self._save_index()
    
    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Search for similar documents"""
        try:
            if self.index.ntotal == 0:
                return []
            
            # Get query embedding
            query_embedding = self.embedding_model.encode([query])
            query_embedding = np.array(query_embedding).astype('float32')
            
            # Search
            distances, indices = self.index.search(query_embedding, min(top_k, self.index.ntotal))
            
            results = []
            for i, (dist, idx) in enumerate(zip(distances[0], indices[0])):
                if idx < len(self.documents):
                    results.append({
                        'content': self.documents[idx],
                        'metadata': self.metadatas[idx],
                        'distance': float(dist),
                        'id': self.ids[idx]
                    })
            
            return results
        except Exception as e:
            print(f"Search error: {e}")
            return []
    
    def get_embedding(self, text: str) -> List[float]:
        """Get embedding for a text"""
        return self.embedding_model.encode(text).tolist()
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the collection"""
        try:
            count = self.index.ntotal
            return {
                'count': count,
                'name': 'faiss_collection',
                'status': 'active' if count > 0 else 'empty'
            }
        except Exception as e:
            return {
                'count': 0,
                'name': 'unknown',
                'status': 'error',
                'error': str(e)
            }
    
    def clear_collection(self) -> None:
        """Clear all documents from collection"""
        try:
            self.index = faiss.IndexFlatL2(self.dimension)
            self.documents = []
            self.metadatas = []
            self.ids = []
            self._save_index()
        except Exception as e:
            print(f"Error clearing collection: {e}")