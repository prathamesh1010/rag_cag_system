from typing import List, Dict, Any
import openai
from .prompt_templates import PromptTemplates
from src.utils.config import config

class ResponseGenerator:
    def __init__(self):
        self.llm_config = config.get_llm_config()
        # Set OpenAI API key
        if self.llm_config.get('api_key'):
            openai.api_key = self.llm_config['api_key']
        else:
            # Try environment variable as fallback
            import os
            openai.api_key = os.getenv('OPENAI_API_KEY', '')
    
    def generate_response(self, query: str, context: List[str], query_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Generate response based on query analysis"""
        
        # Select appropriate template
        template_methods = {
            "factual": PromptTemplates.get_factual_template,
            "analytical": PromptTemplates.get_analytical_template,
            "comparative": PromptTemplates.get_comparative_template,
            "creative": PromptTemplates.get_creative_template
        }
        
        template_func = template_methods.get(
            query_analysis['query_type'],
            PromptTemplates.get_conditional_template
        )
        
        if query_analysis['query_type'] == 'conditional':
            prompt = template_func(context, query, query_analysis)
        else:
            prompt = template_func(context, query)
        
        try:
            if self.llm_config['provider'] == 'openai' and openai.api_key:
                response = self._call_openai(prompt)
            else:
                response = self._call_fallback(prompt, query_analysis)
            
            return {
                "answer": response,
                "context_used": context,
                "query_analysis": query_analysis,
                "prompt_template": query_analysis['query_type']
            }
        except Exception as e:
            return {
                "answer": f"I apologize, but I encountered an error: {str(e)}. Please check your API configuration.",
                "context_used": context,
                "query_analysis": query_analysis,
                "error": True
            }
    
    def _call_openai(self, prompt: str) -> str:
        """Call OpenAI API"""
        try:
            client = openai.OpenAI()
            response = client.chat.completions.create(
                model=self.llm_config['model_name'],
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that provides accurate information based on the given context."},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.llm_config['temperature'],
                max_tokens=self.llm_config['max_tokens']
            )
            
            return response.choices[0].message.content
        except Exception as e:
            return f"OpenAI API error: {str(e)}. Please check your API key and configuration."
    
    def _call_fallback(self, prompt: str, query_analysis: Dict[str, Any]) -> str:
        """Fallback response when no LLM is available - generates simple answer from context"""
        # Extract context from prompt
        import re
        context_match = re.search(r'Context:(.*?)(?:Question:|$)', prompt, re.DOTALL)
        question_match = re.search(r'Question:(.*?)(?:$)', prompt, re.DOTALL)
        
        context_text = context_match.group(1).strip() if context_match else ""
        question_text = question_match.group(1).strip() if question_match else query_analysis.get('query', '')
        
        if not context_text:
            return """⚠️ No documents have been uploaded yet. 

To use this RAG system:
1. Go to the "📁 Document Upload" tab
2. Upload PDF, DOCX, or TXT files
3. Click "🚀 Process Documents"
4. Return here to ask questions about your documents

Alternatively, set up an OpenAI API key in Settings for enhanced responses."""
        
        # Simple extractive summarization - find relevant sentences
        sentences = [s.strip() for s in context_text.split('.') if len(s.strip()) > 20]
        
        # Score sentences based on query terms
        query_terms = set(question_text.lower().split())
        scored_sentences = []
        for sent in sentences[:10]:  # Limit to first 10 sentences
            score = sum(1 for term in query_terms if term in sent.lower())
            if score > 0:
                scored_sentences.append((score, sent))
        
        scored_sentences.sort(reverse=True, key=lambda x: x[0])
        
        if scored_sentences:
            answer = ". ".join([sent for _, sent in scored_sentences[:3]]) + "."
            return f"""Based on the uploaded documents:

{answer}

📝 Note: This is a basic answer generated without an LLM. For more comprehensive responses:
• Configure OpenAI API key in Settings
• The system will provide detailed, context-aware answers

Context sources: {len(sentences)} relevant passages found."""
        else:
            return f"""I found some context related to your query, but it may not directly answer your question.

Available context summary: The documents contain information about {context_text[:200]}...

💡 Tip: Try rephrasing your question or ensure your documents contain relevant information.

For better answers, configure an OpenAI API key in Settings."""