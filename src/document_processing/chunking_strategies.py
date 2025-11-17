from typing import List, Dict, Any
import re
from src.utils.config import config

class ChunkingStrategy:
    def __init__(self):
        self.chunk_config = config.settings['chunking']
    
    def split_text(self, text: str) -> List[str]:
        raise NotImplementedError

class RecursiveCharacterSplitter(ChunkingStrategy):
    def split_text(self, text: str) -> List[str]:
        """Split text recursively by separators"""
        chunks = []
        separators = self.chunk_config['separators']
        
        def recursive_split(chunk: str, separator_index: int = 0) -> List[str]:
            if separator_index >= len(separators):
                return [chunk]
            
            separator = separators[separator_index]
            parts = chunk.split(separator)
            
            if len(parts) == 1:
                return recursive_split(chunk, separator_index + 1)
            
            results = []
            current_chunk = ""
            
            for part in parts:
                if len(current_chunk + separator + part) <= self.chunk_config['chunk_size']:
                    if current_chunk:
                        current_chunk += separator + part
                    else:
                        current_chunk = part
                else:
                    if current_chunk:
                        results.extend(recursive_split(current_chunk, separator_index + 1))
                    current_chunk = part
            
            if current_chunk:
                results.extend(recursive_split(current_chunk, separator_index + 1))
            
            return results
        
        # Initial split by paragraphs
        paragraphs = text.split('\n\n')
        for paragraph in paragraphs:
            if len(paragraph) <= self.chunk_config['chunk_size']:
                chunks.append(paragraph)
            else:
                chunks.extend(recursive_split(paragraph))
        
        return chunks

class SemanticChunking(ChunkingStrategy):
    def split_text(self, text: str) -> List[str]:
        """Split text based on semantic boundaries"""
        sentences = re.split(r'[.!?]+', text)
        chunks = []
        current_chunk = ""
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
                
            if len(current_chunk + " " + sentence) <= self.chunk_config['chunk_size']:
                if current_chunk:
                    current_chunk += " " + sentence
                else:
                    current_chunk = sentence
            else:
                if current_chunk:
                    chunks.append(current_chunk)
                current_chunk = sentence
        
        if current_chunk:
            chunks.append(current_chunk)
        
        return chunks

class ChunkingFactory:
    @staticmethod
    def get_chunker(strategy: str = "recursive") -> ChunkingStrategy:
        strategies = {
            "recursive": RecursiveCharacterSplitter,
            "semantic": SemanticChunking
        }
        
        if strategy not in strategies:
            raise ValueError(f"Unknown chunking strategy: {strategy}")
        
        return strategies[strategy]()