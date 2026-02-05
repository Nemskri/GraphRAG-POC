"""
Graph RAG implementation using knowledge graph extraction and traversal.
"""

import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import List, Dict, Any, Optional, Set, Tuple

from dotenv import load_dotenv
from openai import OpenAI

from ingest import load_chunks


# Load environment variables
load_dotenv()


class KnowledgeGraph:
    """Knowledge graph storage and operations."""
    
    def __init__(self):
        """Initialize empty knowledge graph."""
        self.entities: Dict[str, Dict[str, Any]] = {}
        self.relationships: List[Dict[str, Any]] = []
        self.entity_to_chunks: Dict[str, Set[int]] = defaultdict(set)
        self.chunk_to_entities: Dict[int, Set[str]] = defaultdict(set)
    
    def add_entity(self, name: str, entity_type: str, chunk_id: int) -> None:
        """Add or update an entity."""
        # Normalize entity name
        name_normalized = name.strip().lower()
        name_display = name.strip()
        
        if name_normalized not in self.entities:
            self.entities[name_normalized] = {
                'name': name_display,
                'type': entity_type,
                'mentions': 0
            }
        
        self.entities[name_normalized]['mentions'] += 1
        self.entity_to_chunks[name_normalized].add(chunk_id)
        self.chunk_to_entities[chunk_id].add(name_normalized)
    
    def add_relationship(
        self,
        source: str,
        target: str,
        relation_type: str,
        chunk_id: int
    ) -> None:
        """Add a relationship between entities."""
        source_norm = source.strip().lower()
        target_norm = target.strip().lower()
        
        self.relationships.append({
            'source': source_norm,
            'target': target_norm,
            'type': relation_type,
            'chunk_id': chunk_id
        })
    
    def get_neighbors(self, entity: str, max_hops: int = 2) -> Dict[str, Any]:
        """
        Get neighboring entities up to max_hops away.
        
        Returns:
            Dict with entities and relationships within the neighborhood
        """
        entity_norm = entity.strip().lower()
        visited = {entity_norm}
        frontier = {entity_norm}
        neighbors = {}
        related_rels = []
        
        for hop in range(max_hops):
            next_frontier = set()
            for ent in frontier:
                # Find relationships involving this entity
                for rel in self.relationships:
                    if rel['source'] == ent:
                        related_rels.append(rel)
                        if rel['target'] not in visited:
                            next_frontier.add(rel['target'])
                            if rel['target'] in self.entities:
                                neighbors[rel['target']] = self.entities[rel['target']]
                    elif rel['target'] == ent:
                        related_rels.append(rel)
                        if rel['source'] not in visited:
                            next_frontier.add(rel['source'])
                            if rel['source'] in self.entities:
                                neighbors[rel['source']] = self.entities[rel['source']]
            
            visited.update(next_frontier)
            frontier = next_frontier
        
        return {
            'center': entity_norm,
            'neighbors': neighbors,
            'relationships': related_rels
        }
    
    def get_chunks_for_entities(self, entities: List[str]) -> Set[int]:
        """Get all chunk IDs associated with a list of entities."""
        chunk_ids = set()
        for entity in entities:
            entity_norm = entity.strip().lower()
            chunk_ids.update(self.entity_to_chunks.get(entity_norm, set()))
        return chunk_ids
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert graph to serializable dict."""
        return {
            'entities': self.entities,
            'relationships': self.relationships,
            'entity_to_chunks': {k: list(v) for k, v in self.entity_to_chunks.items()},
            'chunk_to_entities': {str(k): list(v) for k, v in self.chunk_to_entities.items()}
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'KnowledgeGraph':
        """Load graph from dict."""
        graph = cls()
        graph.entities = data.get('entities', {})
        graph.relationships = data.get('relationships', [])
        graph.entity_to_chunks = defaultdict(set, {
            k: set(v) for k, v in data.get('entity_to_chunks', {}).items()
        })
        graph.chunk_to_entities = defaultdict(set, {
            int(k): set(v) for k, v in data.get('chunk_to_entities', {}).items()
        })
        return graph


class GraphRAG:
    """Graph RAG system using knowledge graph for retrieval."""
    
    ENTITY_EXTRACTION_PROMPT = """Extract entities and relationships from the following text.

Return a JSON object with this structure:
{{
    "entities": [
        {{"name": "Entity Name", "type": "Person|Place|Organization|Event|Object|Concept"}}
    ],
    "relationships": [
        {{"source": "Entity1", "target": "Entity2", "type": "relationship_type"}}
    ]
}}

Rules:
- Extract all named entities (people, places, organizations, events, objects)
- Extract meaningful relationships between entities
- Use descriptive relationship types like "works_at", "located_in", "friend_of", "created_by", etc.
- Be thorough but avoid duplicates
- Return ONLY valid JSON, no other text

Text:
{text}"""

    QUERY_ENTITY_PROMPT = """Extract the key entities mentioned in this question that we need to look up.

Return a JSON object with this structure:
{{
    "entities": ["entity1", "entity2"]
}}

Only include entities that are specifically mentioned or clearly implied in the question.
Return ONLY valid JSON.

Question: {question}"""

    def __init__(
        self,
        chunks_path: Optional[Path] = None,
        graph_path: Optional[Path] = None
    ):
        """
        Initialize the Graph RAG system.
        
        Args:
            chunks_path: Path to chunks.json
            graph_path: Path to knowledge_graph.json
        """
        base_dir = Path(__file__).parent.parent
        self.chunks_path = chunks_path or base_dir / 'data' / 'chunks.json'
        self.graph_path = graph_path or base_dir / 'data' / 'knowledge_graph.json'
        
        # Load chunks
        self.chunks = load_chunks(self.chunks_path)
        self.chunk_map = {chunk['id']: chunk for chunk in self.chunks}
        
        # Initialize or load graph
        self.graph = KnowledgeGraph()
        if self.graph_path.exists():
            self.load_graph()
        
        # Initialize OpenAI client
        api_key = os.getenv('LLM_KEY') or os.getenv('OPENAI_API_KEY')
        if not api_key:
            raise ValueError("No API key found. Set LLM_KEY or OPENAI_API_KEY in .env")
        self.llm_client = OpenAI(api_key=api_key)
    
    def load_graph(self) -> None:
        """Load knowledge graph from file."""
        with open(self.graph_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        self.graph = KnowledgeGraph.from_dict(data)
        print(f"Loaded graph with {len(self.graph.entities)} entities and {len(self.graph.relationships)} relationships")
    
    def save_graph(self) -> None:
        """Save knowledge graph to file."""
        with open(self.graph_path, 'w', encoding='utf-8') as f:
            json.dump(self.graph.to_dict(), f, indent=2, ensure_ascii=False)
        print(f"Saved graph to {self.graph_path}")
    
    BATCH_EXTRACTION_PROMPT = """Extract key entities and relationships from these chunks. Be concise.

Return JSON:
{{"chunks":[{{"chunk_id":<id>,"entities":[{{"name":"X","type":"Person|Place|Org|Object"}}],"relationships":[{{"source":"X","target":"Y","type":"rel"}}]}}]}}

{chunks_text}"""

    def extract_from_batch(
        self,
        chunks: List[Dict[str, Any]],
        model: str = 'gpt-4o-mini',
        max_tokens: int = 2000
    ) -> List[Dict[str, Any]]:
        """
        Extract entities and relationships from a batch of chunks.
        
        Args:
            chunks: List of chunk dicts with 'content' and 'id'
            model: OpenAI model to use
            max_tokens: Maximum tokens for response
            
        Returns:
            List of dicts with entities and relationships per chunk
        """
        # Format chunks for the prompt
        chunks_text_parts = []
        for chunk in chunks:
            safe_content = chunk['content'].replace('{', '{{').replace('}', '}}')
            chunks_text_parts.append(f"--- CHUNK ID: {chunk['id']} ---\n{safe_content}")
        
        chunks_text = "\n\n".join(chunks_text_parts)
        prompt = self.BATCH_EXTRACTION_PROMPT.format(chunks_text=chunks_text)
        
        try:
            response = self.llm_client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=max_tokens,
                response_format={"type": "json_object"}
            )
            
            content = response.choices[0].message.content
            
            # Handle potential truncation - try to fix incomplete JSON
            if not content.strip().endswith('}'):
                # Find last complete chunk entry
                last_bracket = content.rfind('}]')
                if last_bracket > 0:
                    content = content[:last_bracket + 2] + '}'
            
            result = json.loads(content)
            return result.get('chunks', [])
        except json.JSONDecodeError as e:
            print(f"JSON parse error (batch skipped): {str(e)[:50]}")
            return []
        except Exception as e:
            print(f"Error extracting from batch: {str(e)[:50]}")
            return []
    
    def build_graph(self, model: str = 'gpt-4o-mini', batch_size: int = 10, verbose: bool = True) -> None:
        """
        Build knowledge graph from all chunks using batched API calls.
        
        Args:
            model: OpenAI model to use for extraction
            batch_size: Number of chunks to process per API call
            verbose: Print progress
        """
        print(f"Building knowledge graph (batch size: {batch_size})...")
        print(f"Total chunks: {len(self.chunks)}, Estimated API calls: {(len(self.chunks) + batch_size - 1) // batch_size}")
        self.graph = KnowledgeGraph()  # Reset graph
        
        # Process in batches
        total_batches = (len(self.chunks) + batch_size - 1) // batch_size
        
        for batch_idx in range(total_batches):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, len(self.chunks))
            batch_chunks = self.chunks[start_idx:end_idx]
            
            if verbose:
                print(f"Processing batch {batch_idx + 1}/{total_batches} (chunks {start_idx + 1}-{end_idx})...")
            
            # Extract from batch
            batch_results = self.extract_from_batch(batch_chunks, model=model)
            
            # Create lookup for chunk IDs in this batch
            batch_chunk_ids = {chunk['id'] for chunk in batch_chunks}
            
            # Process results
            for result in batch_results:
                chunk_id = result.get('chunk_id')
                if chunk_id is None or chunk_id not in batch_chunk_ids:
                    # Try to match by index if ID not returned correctly
                    continue
                
                # Add entities
                for entity in result.get('entities', []):
                    if entity.get('name'):
                        self.graph.add_entity(
                            name=entity['name'],
                            entity_type=entity.get('type', 'Unknown'),
                            chunk_id=chunk_id
                        )
                
                # Add relationships
                for rel in result.get('relationships', []):
                    if rel.get('source') and rel.get('target'):
                        self.graph.add_relationship(
                            source=rel['source'],
                            target=rel['target'],
                            relation_type=rel.get('type', 'related_to'),
                            chunk_id=chunk_id
                        )
            
            # Progress update
            if verbose:
                print(f"  → Entities: {len(self.graph.entities)}, Relationships: {len(self.graph.relationships)}")
        
        print(f"\nGraph built: {len(self.graph.entities)} entities, {len(self.graph.relationships)} relationships")
        self.save_graph()
    
    def extract_query_entities(
        self,
        question: str,
        model: str = 'gpt-4o-mini'
    ) -> List[str]:
        """Extract entities from a user question."""
        prompt = self.QUERY_ENTITY_PROMPT.format(question=question)
        
        try:
            response = self.llm_client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                response_format={"type": "json_object"}
            )
            
            result = json.loads(response.choices[0].message.content)
            return result.get('entities', [])
        except Exception as e:
            print(f"Error extracting query entities: {e}")
            return []
    
    def retrieve(
        self,
        query: str,
        max_hops: int = 2,
        max_chunks: int = 5
    ) -> Dict[str, Any]:
        """
        Retrieve relevant context using graph traversal.
        
        Args:
            query: User query
            max_hops: Maximum graph traversal hops
            max_chunks: Maximum number of chunks to retrieve
            
        Returns:
            Dict with entities, relationships, and chunks
        """
        # Extract entities from query
        query_entities = self.extract_query_entities(query)
        
        if not query_entities:
            return {
                'query_entities': [],
                'graph_context': {},
                'chunks': []
            }
        
        # Find matching entities in graph
        matched_entities = []
        for qe in query_entities:
            qe_norm = qe.strip().lower()
            # Exact match
            if qe_norm in self.graph.entities:
                matched_entities.append(qe_norm)
            else:
                # Partial match
                for ent in self.graph.entities:
                    if qe_norm in ent or ent in qe_norm:
                        matched_entities.append(ent)
        
        if not matched_entities:
            return {
                'query_entities': query_entities,
                'graph_context': {},
                'chunks': []
            }
        
        # Get graph neighborhood for each entity
        all_neighbors = {}
        all_relationships = []
        
        for entity in matched_entities:
            neighborhood = self.graph.get_neighbors(entity, max_hops=max_hops)
            all_neighbors.update(neighborhood['neighbors'])
            all_relationships.extend(neighborhood['relationships'])
        
        # Get relevant chunks
        entities_to_lookup = list(matched_entities) + list(all_neighbors.keys())
        chunk_ids = self.graph.get_chunks_for_entities(entities_to_lookup)
        
        # Prioritize chunks with more relevant entities
        chunk_scores = defaultdict(int)
        for cid in chunk_ids:
            chunk_entities = self.graph.chunk_to_entities.get(cid, set())
            for ent in matched_entities:
                if ent in chunk_entities:
                    chunk_scores[cid] += 2  # Higher weight for direct matches
            for ent in all_neighbors:
                if ent in chunk_entities:
                    chunk_scores[cid] += 1
        
        # Sort chunks by score
        sorted_chunks = sorted(chunk_scores.keys(), key=lambda x: chunk_scores[x], reverse=True)
        top_chunks = sorted_chunks[:max_chunks]
        
        # Get chunk content
        chunks = [self.chunk_map[cid] for cid in top_chunks if cid in self.chunk_map]
        
        return {
            'query_entities': query_entities,
            'matched_entities': matched_entities,
            'graph_context': {
                'neighbors': all_neighbors,
                'relationships': all_relationships[:20]  # Limit relationships
            },
            'chunks': chunks
        }
    
    def generate_response(
        self,
        query: str,
        retrieval_result: Dict[str, Any],
        model: str = 'gpt-4o-mini'
    ) -> Dict[str, Any]:
        """
        Generate a response using graph context and chunks.
        
        Args:
            query: User query
            retrieval_result: Output from retrieve()
            model: OpenAI model to use
            
        Returns:
            Dict with response and metadata
        """
        # Build context from graph
        graph_context_parts = []
        
        # Add relationship information
        if retrieval_result['graph_context'].get('relationships'):
            rels = retrieval_result['graph_context']['relationships']
            rel_strs = []
            seen = set()
            for rel in rels:
                rel_str = f"{rel['source']} --[{rel['type']}]--> {rel['target']}"
                if rel_str not in seen:
                    rel_strs.append(rel_str)
                    seen.add(rel_str)
            if rel_strs:
                graph_context_parts.append("Relationships:\n" + "\n".join(rel_strs[:15]))
        
        # Add chunk content
        chunk_parts = []
        for i, chunk in enumerate(retrieval_result['chunks'], 1):
            chunk_parts.append(f"[{i}] (Source: {chunk['source']})\n{chunk['content']}")
        
        # Combine context
        full_context = ""
        if graph_context_parts:
            full_context += "=== Knowledge Graph Context ===\n"
            full_context += "\n\n".join(graph_context_parts)
            full_context += "\n\n"
        
        if chunk_parts:
            full_context += "=== Document Excerpts ===\n"
            full_context += "\n\n".join(chunk_parts)
        
        if not full_context.strip():
            full_context = "No relevant context found in the knowledge base."
        
        # Build prompt
        system_prompt = """You are a helpful assistant that answers questions using a knowledge graph and document excerpts.
The knowledge graph shows relationships between entities. Use these relationships to reason about connections.
Also use the document excerpts for supporting details.
If you can't answer from the provided context, say so.
Be concise but thorough."""
        
        user_prompt = f"""Context:
{full_context}

Question: {query}

Answer based on the context above, paying special attention to relationships between entities:"""
        
        # Call LLM
        start_time = time.time()
        response = self.llm_client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.1
        )
        latency = time.time() - start_time
        
        return {
            'answer': response.choices[0].message.content,
            'model': model,
            'latency_seconds': latency,
            'prompt_tokens': response.usage.prompt_tokens,
            'completion_tokens': response.usage.completion_tokens,
            'total_tokens': response.usage.total_tokens
        }
    
    def query(
        self,
        question: str,
        max_hops: int = 2,
        max_chunks: int = 5,
        model: str = 'gpt-4o-mini'
    ) -> Dict[str, Any]:
        """
        Full Graph RAG pipeline: retrieve and generate.
        
        Args:
            question: User question
            max_hops: Maximum graph traversal hops
            max_chunks: Maximum chunks to retrieve
            model: LLM model to use
            
        Returns:
            Dict with answer, graph context, chunks, and metadata
        """
        # Retrieve
        start_time = time.time()
        retrieval_result = self.retrieve(question, max_hops=max_hops, max_chunks=max_chunks)
        retrieval_time = time.time() - start_time
        
        # Generate
        response = self.generate_response(question, retrieval_result, model=model)
        
        return {
            'question': question,
            'answer': response['answer'],
            'query_entities': retrieval_result['query_entities'],
            'matched_entities': retrieval_result.get('matched_entities', []),
            'graph_context': retrieval_result['graph_context'],
            'retrieved_chunks': retrieval_result['chunks'],
            'retrieval_time_seconds': retrieval_time,
            'generation_time_seconds': response['latency_seconds'],
            'total_time_seconds': retrieval_time + response['latency_seconds'],
            'model': response['model'],
            'tokens': {
                'prompt': response['prompt_tokens'],
                'completion': response['completion_tokens'],
                'total': response['total_tokens']
            }
        }


def main():
    """Demo and graph building for Graph RAG system."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Graph RAG System')
    parser.add_argument('--build', action='store_true', help='Build the knowledge graph')
    parser.add_argument('--query', type=str, help='Query the system')
    parser.add_argument('--model', type=str, default='gpt-4o-mini', 
                        help='LLM model for extraction (default: gpt-4o-mini)')
    parser.add_argument('--batch-size', type=int, default=5,
                        help='Chunks per API call (default: 5)')
    parser.add_argument('--max-tokens', type=int, default=800,
                        help='Max tokens per response (default: 800)')
    parser.add_argument('--limit', type=int, default=None,
                        help='Limit number of chunks to process (for POC/testing)')
    args = parser.parse_args()
    
    print("=" * 50)
    print("Graph RAG System")
    print("=" * 50)
    
    try:
        rag = GraphRAG()
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please run ingest.py first.")
        return
    
    if args.build:
        # Limit chunks if specified
        if args.limit:
            rag.chunks = rag.chunks[:args.limit]
            print(f"\nLimited to {len(rag.chunks)} chunks (--limit {args.limit})")
        
        print(f"Building graph from {len(rag.chunks)} chunks...")
        print(f"Model: {args.model}, Batch size: {args.batch_size}, Max tokens: {args.max_tokens}")
        rag.build_graph(model=args.model, batch_size=args.batch_size)
        return
    
    if not rag.graph.entities:
        print("\nNo knowledge graph found. Run with --build first.")
        return
    
    print(f"\nLoaded graph: {len(rag.graph.entities)} entities, {len(rag.graph.relationships)} relationships")
    
    if args.query:
        question = args.query
    else:
        question = "What is the main topic of these documents?"
    
    print(f"\nQuery: {question}")
    print("-" * 50)
    
    result = rag.query(question)
    
    print(f"\nAnswer: {result['answer']}")
    print(f"\nQuery Entities: {result['query_entities']}")
    print(f"Matched Entities: {result['matched_entities']}")
    print(f"Related Entities: {len(result['graph_context'].get('neighbors', {}))} found")
    print(f"Relationships used: {len(result['graph_context'].get('relationships', []))}")
    print(f"Chunks retrieved: {len(result['retrieved_chunks'])}")
    print(f"\nTimings:")
    print(f"  Retrieval: {result['retrieval_time_seconds']:.3f}s")
    print(f"  Generation: {result['generation_time_seconds']:.3f}s")
    print(f"  Total: {result['total_time_seconds']:.3f}s")
    print(f"Tokens used: {result['tokens']['total']}")


if __name__ == '__main__':
    main()
