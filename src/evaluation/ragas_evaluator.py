from ragas import evaluate
from ragas.metrics import (
    answer_relevance,
    faithfulness,
    context_precision,
)
from datasets import Dataset
import pandas as pd
from typing import List, Dict, Any

class RAGASEvaluator:
    def __init__(self):
        self.metrics = [
            answer_relevance,
            faithfulness, 
            context_precision,
        ]
    
    def evaluate_single(self, question: str, answer: str, contexts: List[str]) -> Dict[str, float]:
        """Evaluate single QA pair"""
        try:
            dataset = Dataset.from_dict({
                'question': [question],
                'answer': [answer],
                'contexts': [contexts]
            })
            
            results = evaluate(dataset, self.metrics)
            return {metric: results[metric] for metric in results.keys()}
        except Exception as e:
            print(f"Evaluation error: {e}")
            return {}
    
    def evaluate_batch(self, qa_pairs: List[Dict[str, Any]]) -> pd.DataFrame:
        """Evaluate multiple QA pairs"""
        questions = [pair['question'] for pair in qa_pairs]
        answers = [pair['answer'] for pair in qa_pairs]
        contexts_list = [pair['contexts'] for pair in qa_pairs]
        
        dataset = Dataset.from_dict({
            'question': questions,
            'answer': answers,
            'contexts': contexts_list
        })
        
        try:
            results = evaluate(dataset, self.metrics)
            
            # Create results dataframe
            results_df = pd.DataFrame({
                'question': questions,
                'answer': answers,
            })
            
            for metric in results.keys():
                results_df[metric] = results[metric]
            
            return results_df
        except Exception as e:
            print(f"Batch evaluation error: {e}")
            return pd.DataFrame()
    
    def calculate_overall_metrics(self, results_df: pd.DataFrame) -> Dict[str, float]:
        """Calculate overall metrics from batch evaluation"""
        if results_df.empty:
            return {}
        
        overall_metrics = {}
        for metric in ['answer_relevance', 'faithfulness', 'context_precision']:
            if metric in results_df.columns:
                overall_metrics[metric] = results_df[metric].mean()
        
        return overall_metrics