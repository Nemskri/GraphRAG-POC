"""
Run comparison tests between Traditional RAG and Graph RAG.
Outputs results to test_runs/ directory as markdown.
"""

import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from traditional_rag import TraditionalRAG
from graph_rag import GraphRAG


# Test queries - mix of simple and relationship-based
TEST_QUERIES = [
    # Simple factoid questions (Traditional RAG should do well)
    {
        "query": "What is the Ageing Potion?",
        "type": "simple",
        "expected": "Traditional RAG should handle this well"
    },
    {
        "query": "What are the ingredients in Amortentia?",
        "type": "simple", 
        "expected": "Both should work"
    },
    # Relationship questions (Graph RAG should excel)
    {
        "query": "What ingredients does the Babbling Beverage contain?",
        "type": "relationship",
        "expected": "Graph RAG can use contains relationships"
    },
    {
        "query": "Which potions use Valerian sprigs?",
        "type": "relationship",
        "expected": "Graph RAG should excel - requires reverse lookup"
    },
    {
        "query": "What is the effect of Veritaserum?",
        "type": "simple",
        "expected": "Both should work"
    },
]


def run_tests():
    """Run all test queries and generate markdown report."""
    
    print("=" * 60)
    print("RAG vs Graph RAG Test Suite")
    print("=" * 60)
    
    # Initialize systems
    print("\nInitializing RAG systems...")
    
    try:
        trad_rag = TraditionalRAG()
        print("✓ Traditional RAG ready")
    except Exception as e:
        print(f"✗ Traditional RAG failed: {e}")
        trad_rag = None
    
    try:
        graph_rag = GraphRAG()
        if not graph_rag.graph.entities:
            print("✗ Graph RAG: No knowledge graph found")
            graph_rag = None
        else:
            print(f"✓ Graph RAG ready ({len(graph_rag.graph.entities)} entities, {len(graph_rag.graph.relationships)} relationships)")
    except Exception as e:
        print(f"✗ Graph RAG failed: {e}")
        graph_rag = None
    
    if not trad_rag and not graph_rag:
        print("\nNo RAG systems available!")
        return
    
    # Run tests
    results = []
    
    for i, test in enumerate(TEST_QUERIES, 1):
        print(f"\n[{i}/{len(TEST_QUERIES)}] Testing: {test['query'][:50]}...")
        
        result = {
            "query": test['query'],
            "type": test['type'],
            "expected": test['expected'],
            "traditional_rag": None,
            "graph_rag": None
        }
        
        # Traditional RAG
        if trad_rag:
            try:
                trad_result = trad_rag.query(test['query'])
                result['traditional_rag'] = {
                    "answer": trad_result['answer'],
                    "chunks": [
                        {
                            "source": c['source'],
                            "similarity": round(c['similarity'], 3),
                            "content": c['content'][:200] + "..." if len(c['content']) > 200 else c['content']
                        }
                        for c in trad_result['retrieved_chunks'][:3]
                    ],
                    "retrieval_time": round(trad_result['retrieval_time_seconds'], 3),
                    "generation_time": round(trad_result['generation_time_seconds'], 3),
                    "total_time": round(trad_result['total_time_seconds'], 3),
                    "tokens": trad_result['tokens']['total']
                }
            except Exception as e:
                result['traditional_rag'] = {"error": str(e)}
        
        # Graph RAG
        if graph_rag:
            try:
                graph_result = graph_rag.query(test['query'])
                result['graph_rag'] = {
                    "answer": graph_result['answer'],
                    "query_entities": graph_result['query_entities'],
                    "matched_entities": graph_result['matched_entities'],
                    "relationships": [
                        f"{r['source']} --[{r['type']}]--> {r['target']}"
                        for r in graph_result['graph_context'].get('relationships', [])[:5]
                    ],
                    "chunks": [
                        {
                            "source": c['source'],
                            "content": c['content'][:200] + "..." if len(c['content']) > 200 else c['content']
                        }
                        for c in graph_result['retrieved_chunks'][:2]
                    ],
                    "retrieval_time": round(graph_result['retrieval_time_seconds'], 3),
                    "generation_time": round(graph_result['generation_time_seconds'], 3),
                    "total_time": round(graph_result['total_time_seconds'], 3),
                    "tokens": graph_result['tokens']['total']
                }
            except Exception as e:
                result['graph_rag'] = {"error": str(e)}
        
        results.append(result)
    
    # Generate markdown report
    generate_markdown_report(results, trad_rag, graph_rag)
    
    print("\n" + "=" * 60)
    print("Tests complete! Report saved to test_runs/")
    print("=" * 60)


def generate_markdown_report(results, trad_rag, graph_rag):
    """Generate a detailed markdown report."""
    
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    report_path = Path(__file__).parent.parent / "test_runs" / f"comparison_{timestamp}.md"
    
    md = []
    
    # Header
    md.append("# RAG vs Graph RAG: Comparison Test Results")
    md.append("")
    md.append(f"**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    md.append("")
    
    # Summary stats
    md.append("## Summary")
    md.append("")
    md.append("| Metric | Traditional RAG | Graph RAG |")
    md.append("|--------|-----------------|-----------|")
    
    if trad_rag:
        md.append(f"| Chunks indexed | {len(trad_rag.chunks)} | - |")
        md.append(f"| Vector dimension | {trad_rag.vector_data['dimension']} | - |")
    if graph_rag:
        md.append(f"| Entities | - | {len(graph_rag.graph.entities)} |")
        md.append(f"| Relationships | - | {len(graph_rag.graph.relationships)} |")
    
    md.append("")
    
    # How it works section
    md.append("## How Each Approach Works")
    md.append("")
    md.append("### Traditional RAG")
    md.append("```")
    md.append("Query → Embed query → Find similar chunks (cosine similarity) → Send to LLM")
    md.append("```")
    md.append("")
    md.append("### Graph RAG")
    md.append("```")
    md.append("Query → Extract entities (LLM) → Match in graph → Traverse relationships")
    md.append("      → Get connected entities → Retrieve linked chunks → Send to LLM")
    md.append("```")
    md.append("")
    
    # Test results
    md.append("---")
    md.append("")
    md.append("## Test Results")
    md.append("")
    
    for i, result in enumerate(results, 1):
        md.append(f"### Test {i}: {result['query']}")
        md.append("")
        md.append(f"**Type:** {result['type']} | **Expected:** {result['expected']}")
        md.append("")
        
        # Traditional RAG
        md.append("#### Traditional RAG")
        md.append("")
        trad = result.get('traditional_rag')
        if trad and 'error' not in trad:
            md.append(f"**Answer:** {trad['answer']}")
            md.append("")
            md.append("**Retrieved Context (via vector similarity):**")
            md.append("")
            for j, chunk in enumerate(trad['chunks'], 1):
                md.append(f"{j}. **{chunk['source']}** (similarity: {chunk['similarity']})")
                md.append(f"   > {chunk['content']}")
                md.append("")
            md.append(f"**Stats:** {trad['total_time']}s total, {trad['tokens']} tokens")
        else:
            md.append(f"Error: {trad.get('error', 'Not available')}")
        md.append("")
        
        # Graph RAG
        md.append("#### Graph RAG")
        md.append("")
        graph = result.get('graph_rag')
        if graph and 'error' not in graph:
            md.append(f"**Answer:** {graph['answer']}")
            md.append("")
            md.append(f"**Step 1 - Entities extracted:** {graph['query_entities']}")
            md.append("")
            md.append(f"**Step 2 - Matched in graph:** {graph['matched_entities']}")
            md.append("")
            md.append("**Step 3 - Relationships found:**")
            if graph['relationships']:
                for rel in graph['relationships']:
                    md.append(f"- `{rel}`")
            else:
                md.append("- (none)")
            md.append("")
            md.append("**Step 4 - Retrieved chunks:**")
            for j, chunk in enumerate(graph['chunks'], 1):
                md.append(f"{j}. **{chunk['source']}**")
                md.append(f"   > {chunk['content']}")
                md.append("")
            md.append(f"**Stats:** {graph['total_time']}s total, {graph['tokens']} tokens")
        else:
            md.append(f"Error: {graph.get('error', 'Not available')}")
        md.append("")
        md.append("---")
        md.append("")
    
    # Conclusions
    md.append("## Key Takeaways")
    md.append("")
    md.append("### When to Use Traditional RAG")
    md.append("- Simple factoid questions")
    md.append("- Keyword-based retrieval is sufficient")
    md.append("- Lower latency requirements")
    md.append("- Simpler setup (no graph building)")
    md.append("")
    md.append("### When to Use Graph RAG")
    md.append("- Questions about relationships between entities")
    md.append("- Multi-hop reasoning required")
    md.append("- \"Which X is related to Y?\" type queries")
    md.append("- Domain has clear entity-relationship structure")
    md.append("")
    md.append("### The Key Insight")
    md.append("")
    md.append("> **Traditional RAG finds similar text. Graph RAG understands connections.**")
    md.append("")
    
    # Write file
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, 'w') as f:
        f.write('\n'.join(md))
    
    print(f"\nReport saved to: {report_path}")
    
    # Also save as latest.md for easy access
    latest_path = report_path.parent / "latest.md"
    with open(latest_path, 'w') as f:
        f.write('\n'.join(md))
    print(f"Also saved as: {latest_path}")


if __name__ == '__main__':
    run_tests()
