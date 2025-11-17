import pytest
import sys
import os

# Add src to path
sys.path.append('src')

from src.generation.response_generator import ResponseGenerator
from src.generation.conditional_engine import ConditionalEngine
from src.generation.prompt_templates import PromptTemplates

class TestGeneration:
    def test_prompt_templates(self):
        """Test prompt template generation"""
        context = ["Test context 1", "Test context 2"]
        question = "Test question"
        
        # Test factual template
        factual_prompt = PromptTemplates.get_factual_template(context, question)
        assert "Based on the following context" in factual_prompt
        assert question in factual_prompt
        
        # Test analytical template
        analytical_prompt = PromptTemplates.get_analytical_template(context, question)
        assert "Analyze the following context" in analytical_prompt
    
    def test_response_generator_initialization(self):
        """Test response generator initialization"""
        generator = ResponseGenerator()
        assert generator is not None
    
    def test_conditional_engine_initialization(self):
        """Test conditional engine initialization"""
        engine = ConditionalEngine()
        assert engine is not None
        assert engine.query_analyzer is not None
        assert engine.retriever is not None
        assert engine.generator is not None

if __name__ == "__main__":
    pytest.main([__file__])