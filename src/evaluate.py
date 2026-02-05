"""
Evaluation framework for comparing Traditional RAG vs Graph RAG.
"""

import json
import os
import sys
import time
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict

from dotenv import load_dotenv
from openai import OpenAI

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from traditional_rag import TraditionalRAG
from graph_rag import GraphRAG

load_dotenv()


@dataclass
class EvaluationResult:
    """Result of evaluating a single query."""
    question: str
    question_type: str  # 'simple', 'multi_hop', 'relationship'
    ground_truth: Optional[str]
    
    # Traditional RAG results
    trad_answer: str
    trad_retrieval_time: float
    trad_generation_time: float
    trad_total_time: float
    trad_tokens: int
    trad_chunks_retrieved: int
    
    # Graph RAG results
    graph_answer: str
    graph_retrieval_time: float
    graph_generation_time: float
    graph_total_time: float
    graph_tokens: int
    graph_entities_matched: int
    graph_relationships_used: int
    
    # Scores (0-5 scale)
    trad_relevance_score: float
    trad_correctness_score: float
    graph_relevance_score: float
    graph_correctness_score: float


class RAGEvaluator:
    """Evaluator for comparing RAG systems."""
    
    JUDGE_PROMPT = """You are an expert evaluator comparing answers from two RAG systems.

Question: {question}
{ground_truth_section}

Answer from Traditional RAG:
{trad_answer}

Answer from Graph RAG:
{graph_answer}

Evaluate each answer on two criteria (score 0-5):
1. **Relevance**: Does the answer address the question? (0=completely off-topic, 5=perfectly relevant)
2. **Correctness**: Is the information accurate? (0=completely wrong, 5=completely accurate)

Return a JSON object:
{{
    "trad_relevance": <score>,
    "trad_correctness": <score>,
    "trad_explanation": "<brief explanation>",
    "graph_relevance": <score>,
    "graph_correctness": <score>,
    "graph_explanation": "<brief explanation>",
    "winner": "traditional|graph|tie",
    "winner_reason": "<why this system won>"
}}

Be objective and fair. Consider that Graph RAG may excel at relationship/multi-hop questions while Traditional RAG may excel at simple factoid questions."""

    def __init__(self):
        """Initialize evaluator with both RAG systems."""
        self.traditional_rag: Optional[TraditionalRAG] = None
        self.graph_rag: Optional[GraphRAG] = None
        
        try:
            self.traditional_rag = TraditionalRAG()
        except Exception as e:
            print(f"Warning: Traditional RAG not available: {e}")
        
        try:
            self.graph_rag = GraphRAG()
            if not self.graph_rag.graph.entities:
                self.graph_rag = None
        except Exception as e:
            print(f"Warning: Graph RAG not available: {e}")
        
        # Initialize judge LLM
        api_key = os.getenv('LLM_KEY') or os.getenv('OPENAI_API_KEY')
        self.llm_client = OpenAI(api_key=api_key) if api_key else None
    
    def evaluate_single(
        self,
        question: str,
        question_type: str = 'general',
        ground_truth: Optional[str] = None,
        model: str = 'gpt-4o-mini'
    ) -> EvaluationResult:
        """
        Evaluate a single question on both systems.
        
        Args:
            question: The question to evaluate
            question_type: Type of question (simple, multi_hop, relationship)
            ground_truth: Optional known correct answer
            model: LLM model to use
            
        Returns:
            EvaluationResult with scores and metrics
        """
        # Query Traditional RAG
        trad_result = None
        if self.traditional_rag:
            trad_result = self.traditional_rag.query(question, model=model)
        
        # Query Graph RAG
        graph_result = None
        if self.graph_rag:
            graph_result = self.graph_rag.query(question, model=model)
        
        # Get LLM-as-judge scores
        scores = self._judge_answers(
            question=question,
            trad_answer=trad_result['answer'] if trad_result else "N/A",
            graph_answer=graph_result['answer'] if graph_result else "N/A",
            ground_truth=ground_truth,
            model=model
        )
        
        return EvaluationResult(
            question=question,
            question_type=question_type,
            ground_truth=ground_truth,
            
            trad_answer=trad_result['answer'] if trad_result else "N/A",
            trad_retrieval_time=trad_result['retrieval_time_seconds'] if trad_result else 0,
            trad_generation_time=trad_result['generation_time_seconds'] if trad_result else 0,
            trad_total_time=trad_result['total_time_seconds'] if trad_result else 0,
            trad_tokens=trad_result['tokens']['total'] if trad_result else 0,
            trad_chunks_retrieved=len(trad_result['retrieved_chunks']) if trad_result else 0,
            
            graph_answer=graph_result['answer'] if graph_result else "N/A",
            graph_retrieval_time=graph_result['retrieval_time_seconds'] if graph_result else 0,
            graph_generation_time=graph_result['generation_time_seconds'] if graph_result else 0,
            graph_total_time=graph_result['total_time_seconds'] if graph_result else 0,
            graph_tokens=graph_result['tokens']['total'] if graph_result else 0,
            graph_entities_matched=len(graph_result.get('matched_entities', [])) if graph_result else 0,
            graph_relationships_used=len(graph_result['graph_context'].get('relationships', [])) if graph_result else 0,
            
            trad_relevance_score=scores.get('trad_relevance', 0),
            trad_correctness_score=scores.get('trad_correctness', 0),
            graph_relevance_score=scores.get('graph_relevance', 0),
            graph_correctness_score=scores.get('graph_correctness', 0)
        )
    
    def _judge_answers(
        self,
        question: str,
        trad_answer: str,
        graph_answer: str,
        ground_truth: Optional[str],
        model: str = 'gpt-4o-mini'
    ) -> Dict[str, Any]:
        """Use LLM as judge to score answers."""
        if not self.llm_client:
            return {
                'trad_relevance': 0, 'trad_correctness': 0,
                'graph_relevance': 0, 'graph_correctness': 0
            }
        
        ground_truth_section = ""
        if ground_truth:
            ground_truth_section = f"\nGround Truth Answer: {ground_truth}\n"
        
        prompt = self.JUDGE_PROMPT.format(
            question=question,
            ground_truth_section=ground_truth_section,
            trad_answer=trad_answer,
            graph_answer=graph_answer
        )
        
        try:
            response = self.llm_client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                response_format={"type": "json_object"}
            )
            return json.loads(response.choices[0].message.content)
        except Exception as e:
            print(f"Judge error: {e}")
            return {
                'trad_relevance': 0, 'trad_correctness': 0,
                'graph_relevance': 0, 'graph_correctness': 0
            }
    
    def evaluate_batch(
        self,
        questions: List[Dict[str, Any]],
        model: str = 'gpt-4o-mini'
    ) -> List[EvaluationResult]:
        """
        Evaluate a batch of questions.
        
        Args:
            questions: List of dicts with 'question', 'type', and optional 'ground_truth'
            model: LLM model to use
            
        Returns:
            List of EvaluationResults
        """
        results = []
        
        for i, q in enumerate(questions):
            print(f"\nEvaluating {i+1}/{len(questions)}: {q['question'][:50]}...")
            result = self.evaluate_single(
                question=q['question'],
                question_type=q.get('type', 'general'),
                ground_truth=q.get('ground_truth'),
                model=model
            )
            results.append(result)
        
        return results
    
    def generate_report(self, results: List[EvaluationResult]) -> Dict[str, Any]:
        """Generate summary report from evaluation results."""
        if not results:
            return {}
        
        # Aggregate metrics
        report = {
            'total_questions': len(results),
            'by_type': {},
            'overall': {
                'traditional_rag': {
                    'avg_relevance': 0,
                    'avg_correctness': 0,
                    'avg_time': 0,
                    'avg_tokens': 0
                },
                'graph_rag': {
                    'avg_relevance': 0,
                    'avg_correctness': 0,
                    'avg_time': 0,
                    'avg_tokens': 0
                }
            },
            'winners': {
                'traditional': 0,
                'graph': 0,
                'tie': 0
            }
        }
        
        # Calculate averages
        trad_relevance = [r.trad_relevance_score for r in results]
        trad_correctness = [r.trad_correctness_score for r in results]
        trad_times = [r.trad_total_time for r in results]
        trad_tokens = [r.trad_tokens for r in results]
        
        graph_relevance = [r.graph_relevance_score for r in results]
        graph_correctness = [r.graph_correctness_score for r in results]
        graph_times = [r.graph_total_time for r in results]
        graph_tokens = [r.graph_tokens for r in results]
        
        report['overall']['traditional_rag'] = {
            'avg_relevance': sum(trad_relevance) / len(trad_relevance),
            'avg_correctness': sum(trad_correctness) / len(trad_correctness),
            'avg_time': sum(trad_times) / len(trad_times),
            'avg_tokens': sum(trad_tokens) / len(trad_tokens)
        }
        
        report['overall']['graph_rag'] = {
            'avg_relevance': sum(graph_relevance) / len(graph_relevance),
            'avg_correctness': sum(graph_correctness) / len(graph_correctness),
            'avg_time': sum(graph_times) / len(graph_times),
            'avg_tokens': sum(graph_tokens) / len(graph_tokens)
        }
        
        # Count winners
        for r in results:
            trad_score = r.trad_relevance_score + r.trad_correctness_score
            graph_score = r.graph_relevance_score + r.graph_correctness_score
            
            if trad_score > graph_score:
                report['winners']['traditional'] += 1
            elif graph_score > trad_score:
                report['winners']['graph'] += 1
            else:
                report['winners']['tie'] += 1
        
        # Group by question type
        types = set(r.question_type for r in results)
        for qtype in types:
            type_results = [r for r in results if r.question_type == qtype]
            report['by_type'][qtype] = {
                'count': len(type_results),
                'trad_avg_score': sum(r.trad_relevance_score + r.trad_correctness_score for r in type_results) / len(type_results) / 2,
                'graph_avg_score': sum(r.graph_relevance_score + r.graph_correctness_score for r in type_results) / len(type_results) / 2
            }
        
        return report


def print_report(report: Dict[str, Any]) -> None:
    """Pretty print evaluation report."""
    print("\n" + "=" * 70)
    print("EVALUATION REPORT")
    print("=" * 70)
    
    print(f"\nTotal Questions Evaluated: {report['total_questions']}")
    
    print("\n" + "-" * 40)
    print("OVERALL SCORES (0-5 scale)")
    print("-" * 40)
    
    trad = report['overall']['traditional_rag']
    graph = report['overall']['graph_rag']
    
    print(f"\n{'Metric':<25} {'Traditional RAG':<18} {'Graph RAG':<18}")
    print("-" * 61)
    print(f"{'Avg Relevance':<25} {trad['avg_relevance']:<18.2f} {graph['avg_relevance']:<18.2f}")
    print(f"{'Avg Correctness':<25} {trad['avg_correctness']:<18.2f} {graph['avg_correctness']:<18.2f}")
    print(f"{'Avg Response Time':<25} {trad['avg_time']:<18.3f}s {graph['avg_time']:<17.3f}s")
    print(f"{'Avg Tokens Used':<25} {trad['avg_tokens']:<18.0f} {graph['avg_tokens']:<18.0f}")
    
    print("\n" + "-" * 40)
    print("WINNER BREAKDOWN")
    print("-" * 40)
    winners = report['winners']
    total = sum(winners.values())
    print(f"Traditional RAG wins: {winners['traditional']} ({winners['traditional']/total*100:.1f}%)")
    print(f"Graph RAG wins: {winners['graph']} ({winners['graph']/total*100:.1f}%)")
    print(f"Ties: {winners['tie']} ({winners['tie']/total*100:.1f}%)")
    
    if report['by_type']:
        print("\n" + "-" * 40)
        print("SCORES BY QUESTION TYPE")
        print("-" * 40)
        for qtype, data in report['by_type'].items():
            print(f"\n{qtype.upper()} ({data['count']} questions):")
            print(f"  Traditional RAG avg: {data['trad_avg_score']:.2f}")
            print(f"  Graph RAG avg: {data['graph_avg_score']:.2f}")


# Sample evaluation questions
SAMPLE_QUESTIONS = [
    # Simple factoid questions (Traditional RAG should do well)
    {
        "question": "What is the main topic of these documents?",
        "type": "simple"
    },
    # Multi-hop questions (Graph RAG should excel)
    {
        "question": "What are the relationships between the main entities mentioned?",
        "type": "multi_hop"
    },
    # Relationship questions (Graph RAG should excel)
    {
        "question": "How are the key concepts connected to each other?",
        "type": "relationship"
    }
]


def main():
    """Run evaluation."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate RAG systems')
    parser.add_argument(
        '--questions', '-q',
        type=str,
        help='Path to JSON file with questions'
    )
    parser.add_argument(
        '--output', '-o',
        type=str,
        help='Path to save results JSON'
    )
    parser.add_argument(
        '--sample',
        action='store_true',
        help='Run with sample questions'
    )
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("RAG Evaluation Framework")
    print("=" * 70)
    
    evaluator = RAGEvaluator()
    
    if not evaluator.traditional_rag and not evaluator.graph_rag:
        print("\nNo RAG systems available. Please set up the systems first.")
        return
    
    # Load questions
    if args.questions:
        with open(args.questions, 'r') as f:
            questions = json.load(f)
    elif args.sample:
        questions = SAMPLE_QUESTIONS
    else:
        print("\nNo questions provided. Use --sample for sample questions or --questions for custom.")
        print("\nExample questions file format:")
        print(json.dumps(SAMPLE_QUESTIONS, indent=2))
        return
    
    print(f"\nEvaluating {len(questions)} questions...")
    
    # Run evaluation
    results = evaluator.evaluate_batch(questions)
    
    # Generate report
    report = evaluator.generate_report(results)
    print_report(report)
    
    # Save results
    if args.output:
        output_data = {
            'report': report,
            'results': [asdict(r) for r in results]
        }
        with open(args.output, 'w') as f:
            json.dump(output_data, f, indent=2)
        print(f"\nResults saved to {args.output}")


if __name__ == '__main__':
    main()
