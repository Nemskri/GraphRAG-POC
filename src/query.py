"""
Unified query interface for comparing Traditional RAG and Graph RAG.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Any, Optional

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from traditional_rag import TraditionalRAG
from graph_rag import GraphRAG


class UnifiedRAG:
    """Unified interface to query both RAG systems."""
    
    def __init__(self):
        """Initialize both RAG systems."""
        self.traditional_rag: Optional[TraditionalRAG] = None
        self.graph_rag: Optional[GraphRAG] = None
        
        # Try to initialize Traditional RAG
        try:
            self.traditional_rag = TraditionalRAG()
            print("✓ Traditional RAG initialized")
        except FileNotFoundError as e:
            print(f"✗ Traditional RAG not available: {e}")
        
        # Try to initialize Graph RAG
        try:
            self.graph_rag = GraphRAG()
            if not self.graph_rag.graph.entities:
                print("✗ Graph RAG: No knowledge graph found. Run: python src/graph_rag.py --build")
                self.graph_rag = None
            else:
                print("✓ Graph RAG initialized")
        except FileNotFoundError as e:
            print(f"✗ Graph RAG not available: {e}")
    
    def query_traditional(
        self,
        question: str,
        top_k: int = 5,
        model: str = 'gpt-4o-mini'
    ) -> Optional[Dict[str, Any]]:
        """Query using Traditional RAG."""
        if not self.traditional_rag:
            return None
        return self.traditional_rag.query(question, top_k=top_k, model=model)
    
    def query_graph(
        self,
        question: str,
        max_hops: int = 2,
        max_chunks: int = 5,
        model: str = 'gpt-4o-mini'
    ) -> Optional[Dict[str, Any]]:
        """Query using Graph RAG."""
        if not self.graph_rag:
            return None
        return self.graph_rag.query(question, max_hops=max_hops, max_chunks=max_chunks, model=model)
    
    def query_both(
        self,
        question: str,
        top_k: int = 5,
        max_hops: int = 2,
        model: str = 'gpt-4o-mini'
    ) -> Dict[str, Any]:
        """
        Query both systems and return comparison.
        
        Args:
            question: User question
            top_k: Number of chunks for Traditional RAG
            max_hops: Graph traversal depth for Graph RAG
            model: LLM model to use
            
        Returns:
            Dict with results from both systems
        """
        results = {
            'question': question,
            'traditional_rag': None,
            'graph_rag': None
        }
        
        # Query Traditional RAG
        if self.traditional_rag:
            print("\n[Traditional RAG] Processing...")
            results['traditional_rag'] = self.query_traditional(
                question, top_k=top_k, model=model
            )
        
        # Query Graph RAG
        if self.graph_rag:
            print("\n[Graph RAG] Processing...")
            results['graph_rag'] = self.query_graph(
                question, max_hops=max_hops, max_chunks=top_k, model=model
            )
        
        return results


def print_comparison(results: Dict[str, Any]) -> None:
    """Pretty print comparison results with full context visibility."""
    print("\n" + "=" * 80)
    print(f"QUESTION: {results['question']}")
    print("=" * 80)
    
    # ==================== TRADITIONAL RAG ====================
    print("\n" + "=" * 80)
    print("TRADITIONAL RAG")
    print("=" * 80)
    
    trad = results.get('traditional_rag')
    if trad:
        # STEP 1: Show retrieved context
        print("\n" + "-" * 40)
        print("STEP 1: RETRIEVED CONTEXT (via vector similarity)")
        print("-" * 40)
        print(f"Retrieved {len(trad['retrieved_chunks'])} chunks based on embedding similarity:\n")
        
        for i, chunk in enumerate(trad['retrieved_chunks'], 1):
            print(f"[Chunk {i}] Source: {chunk['source']} | Similarity: {chunk['similarity']:.3f}")
            print("-" * 40)
            # Show truncated content
            content = chunk['content'][:300] + "..." if len(chunk['content']) > 300 else chunk['content']
            print(content)
            print()
        
        # STEP 2: Show LLM answer
        print("-" * 40)
        print("STEP 2: LLM ANSWER (using above context)")
        print("-" * 40)
        print(f"\n{trad['answer']}")
        
        # Stats
        print("\n" + "-" * 40)
        print("STATS")
        print("-" * 40)
        print(f"Retrieval time: {trad['retrieval_time_seconds']:.3f}s")
        print(f"Generation time: {trad['generation_time_seconds']:.3f}s")
        print(f"Tokens used: {trad['tokens']['total']}")
    else:
        print("\n[Not available - run embeddings.py first]")
    
    # ==================== GRAPH RAG ====================
    print("\n" + "=" * 80)
    print("GRAPH RAG")
    print("=" * 80)
    
    graph = results.get('graph_rag')
    if graph:
        # STEP 1: Entity extraction from query
        print("\n" + "-" * 40)
        print("STEP 1: ENTITIES EXTRACTED FROM QUERY")
        print("-" * 40)
        print(f"Query entities identified: {graph['query_entities']}")
        print(f"Matched in knowledge graph: {graph['matched_entities']}")
        
        # STEP 2: Graph traversal - relationships
        print("\n" + "-" * 40)
        print("STEP 2: GRAPH TRAVERSAL (relationships found)")
        print("-" * 40)
        rels = graph['graph_context'].get('relationships', [])
        if rels:
            seen = set()
            for rel in rels[:10]:  # Show up to 10 relationships
                rel_str = f"{rel['source']} --[{rel['type']}]--> {rel['target']}"
                if rel_str not in seen:
                    print(f"  {rel_str}")
                    seen.add(rel_str)
            if len(rels) > 10:
                print(f"  ... and {len(rels) - 10} more relationships")
        else:
            print("  No relationships found")
        
        # STEP 3: Connected entities
        print("\n" + "-" * 40)
        print("STEP 3: CONNECTED ENTITIES (neighbors in graph)")
        print("-" * 40)
        neighbors = graph['graph_context'].get('neighbors', {})
        if neighbors:
            for name, data in list(neighbors.items())[:8]:
                print(f"  {name} ({data.get('type', 'Unknown')})")
            if len(neighbors) > 8:
                print(f"  ... and {len(neighbors) - 8} more entities")
        else:
            print("  No connected entities found")
        
        # STEP 4: Retrieved chunks based on entities
        print("\n" + "-" * 40)
        print("STEP 4: RETRIEVED CHUNKS (linked to entities)")
        print("-" * 40)
        chunks = graph.get('retrieved_chunks', [])
        if chunks:
            for i, chunk in enumerate(chunks[:3], 1):
                print(f"\n[Chunk {i}] Source: {chunk['source']}")
                content = chunk['content'][:250] + "..." if len(chunk['content']) > 250 else chunk['content']
                print(content)
        else:
            print("No chunks retrieved")
        
        # STEP 5: LLM answer
        print("\n" + "-" * 40)
        print("STEP 5: LLM ANSWER (using graph context + chunks)")
        print("-" * 40)
        print(f"\n{graph['answer']}")
        
        # Stats
        print("\n" + "-" * 40)
        print("STATS")
        print("-" * 40)
        print(f"Retrieval time: {graph['retrieval_time_seconds']:.3f}s")
        print(f"Generation time: {graph['generation_time_seconds']:.3f}s")
        print(f"Tokens used: {graph['tokens']['total']}")
        
        print(f"\n--- Performance ---")
        print(f"Retrieval time: {graph['retrieval_time_seconds']:.3f}s")
        print(f"Generation time: {graph['generation_time_seconds']:.3f}s")
        print(f"Total time: {graph['total_time_seconds']:.3f}s")
        print(f"Tokens used: {graph['tokens']['total']}")
    else:
        print("\n[Not available - run graph_rag.py --build first]")
    
    # Summary comparison
    if trad and graph:
        print("\n" + "=" * 70)
        print("COMPARISON SUMMARY")
        print("=" * 70)
        print(f"\n{'Metric':<25} {'Traditional RAG':<20} {'Graph RAG':<20}")
        print("-" * 65)
        print(f"{'Total Time':<25} {trad['total_time_seconds']:.3f}s{'':<14} {graph['total_time_seconds']:.3f}s")
        print(f"{'Tokens Used':<25} {trad['tokens']['total']:<20} {graph['tokens']['total']:<20}")
        print(f"{'Context Type':<25} {'Similarity-based':<20} {'Graph-traversal':<20}")


def main():
    """Main entry point for unified query interface."""
    parser = argparse.ArgumentParser(
        description='Query both Traditional RAG and Graph RAG systems'
    )
    parser.add_argument(
        'question',
        nargs='?',
        default=None,
        help='Question to ask (or use --interactive)'
    )
    parser.add_argument(
        '--traditional', '-t',
        action='store_true',
        help='Only use Traditional RAG'
    )
    parser.add_argument(
        '--graph', '-g',
        action='store_true',
        help='Only use Graph RAG'
    )
    parser.add_argument(
        '--interactive', '-i',
        action='store_true',
        help='Interactive mode for multiple questions'
    )
    parser.add_argument(
        '--top-k', '-k',
        type=int,
        default=5,
        help='Number of chunks to retrieve (default: 5)'
    )
    parser.add_argument(
        '--hops',
        type=int,
        default=2,
        help='Graph traversal depth (default: 2)'
    )
    parser.add_argument(
        '--model', '-m',
        type=str,
        default='gpt-4o-mini',
        help='LLM model to use (default: gpt-4o-mini)'
    )
    parser.add_argument(
        '--json',
        action='store_true',
        help='Output results as JSON'
    )
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("RAG Comparison System")
    print("=" * 70)
    
    # Initialize systems
    unified = UnifiedRAG()
    
    if not unified.traditional_rag and not unified.graph_rag:
        print("\nNo RAG systems available. Please run:")
        print("  1. python src/ingest.py")
        print("  2. python src/embeddings.py")
        print("  3. python src/graph_rag.py --build")
        return
    
    def process_question(question: str):
        if args.traditional:
            result = unified.query_traditional(question, top_k=args.top_k, model=args.model)
            if args.json:
                print(json.dumps(result, indent=2, default=str))
            else:
                print(f"\nAnswer: {result['answer']}")
        elif args.graph:
            result = unified.query_graph(question, max_hops=args.hops, max_chunks=args.top_k, model=args.model)
            if args.json:
                print(json.dumps(result, indent=2, default=str))
            else:
                print(f"\nAnswer: {result['answer']}")
        else:
            results = unified.query_both(
                question,
                top_k=args.top_k,
                max_hops=args.hops,
                model=args.model
            )
            if args.json:
                print(json.dumps(results, indent=2, default=str))
            else:
                print_comparison(results)
    
    if args.interactive:
        print("\nInteractive mode. Type 'quit' or 'exit' to stop.\n")
        while True:
            try:
                question = input("\nQuestion: ").strip()
                if question.lower() in ['quit', 'exit', 'q']:
                    print("Goodbye!")
                    break
                if not question:
                    continue
                process_question(question)
            except KeyboardInterrupt:
                print("\nGoodbye!")
                break
    elif args.question:
        process_question(args.question)
    else:
        parser.print_help()
        print("\n\nExample usage:")
        print('  python src/query.py "What is the main topic?"')
        print('  python src/query.py -i  # Interactive mode')
        print('  python src/query.py -t "Who is Harry Potter?"  # Traditional only')
        print('  python src/query.py -g "Who are Harry\'s parents?"  # Graph only')


if __name__ == '__main__':
    main()
