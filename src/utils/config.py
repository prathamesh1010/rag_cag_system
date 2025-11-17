import os
from typing import Dict, Any
import yaml

class Config:
    def __init__(self, config_path: str = "config/settings.yaml"):
        self.config_path = config_path
        self.settings = self._load_config()
        
    def _load_config(self) -> Dict[str, Any]:
        # Default configuration
        default_config = {
            'embedding': {
                'model_name': "sentence-transformers/all-mpnet-base-v2",
                'model_dim': 768,
                'device': "cpu"
            },
            'llm': {
                'provider': "openai",
                'model_name': "gpt-3.5-turbo",
                'temperature': 0.1,
                'max_tokens': 1000,
                'api_key': os.getenv("OPENAI_API_KEY", "")
            },
            'vector_store': {
                'type': "chromadb",
                'persist_directory': "./data/vector_store",
                'collection_name': "enterprise_docs"
            },
            'retrieval': {
                'top_k': 5,
                'search_type': "hybrid",
                'score_threshold': 0.7
            },
            'chunking': {
                'chunk_size': 1000,
                'chunk_overlap': 200,
                'separators': ["\n\n", "\n", ".", " "]
            },
            'evaluation': {
                'ragas_metrics': ["answer_relevance", "faithfulness", "context_precision"]
            }
        }
        
        try:
            with open(self.config_path, 'r') as file:
                user_config = yaml.safe_load(file)
                if user_config:
                    self._merge_dicts(default_config, user_config)
        except FileNotFoundError:
            print(f"Config file {self.config_path} not found, using defaults")
        
        return default_config
    
    def _merge_dicts(self, default: Dict, user: Dict):
        for key, value in user.items():
            if key in default and isinstance(default[key], dict) and isinstance(value, dict):
                self._merge_dicts(default[key], value)
            else:
                default[key] = value
    
    def get_embedding_config(self) -> Dict[str, Any]:
        return self.settings['embedding']
    
    def get_llm_config(self) -> Dict[str, Any]:
        return self.settings['llm']
    
    def get_vector_store_config(self) -> Dict[str, Any]:
        return self.settings['vector_store']
    
    def get_retrieval_config(self) -> Dict[str, Any]:
        return self.settings['retrieval']

config = Config()