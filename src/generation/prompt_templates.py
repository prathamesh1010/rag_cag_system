from typing import List, Dict, Any

class PromptTemplates:
    @staticmethod
    def get_factual_template(context: List[str], question: str) -> str:
        return f"""Based on the following context, provide a concise and accurate answer to the question.

Context:
{chr(10).join([f'- {text}' for text in context])}

Question: {question}

Answer:"""

    @staticmethod
    def get_analytical_template(context: List[str], question: str) -> str:
        return f"""Analyze the following context and provide a comprehensive analysis addressing the question.

Context:
{chr(10).join([f'- {text}' for text in context])}

Question: {question}

Provide your analysis with the following structure:
1. Key points from the context
2. Analysis and insights
3. Conclusion

Analysis:"""

    @staticmethod
    def get_comparative_template(context: List[str], question: str) -> str:
        return f"""Compare the relevant information from the context to address the question.

Context:
{chr(10).join([f'- {text}' for text in context])}

Question: {question}

Provide a comparison in table format with clear distinctions:

Comparison:"""

    @staticmethod
    def get_creative_template(context: List[str], question: str) -> str:
        return f"""Use the context as inspiration and generate creative ideas for the question.

Context:
{chr(10).join([f'- {text}' for text in context])}

Question: {question}

Generate creative ideas in bullet points:"""

    @staticmethod
    def get_conditional_template(context: List[str], question: str, query_analysis: Dict[str, Any]) -> str:
        """Dynamic template based on query analysis"""
        base_template = f"""Based on the query type ({query_analysis['query_type']}) and complexity ({query_analysis['complexity']}), provide an appropriate response.

Context:
{chr(10).join([f'- {text}' for text in context])}

Question: {question}

Query Analysis:
- Type: {query_analysis['query_type']}
- Complexity: {query_analysis['complexity']}
- Expected Format: {query_analysis['expected_output_format']}

Please provide a response in the {query_analysis['expected_output_format']} format:"""
        
        return base_template