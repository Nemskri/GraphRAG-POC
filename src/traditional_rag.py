"""
Traditional RAG implementation using vector similarity search.
"""

import json
import os
import time
from pathlib import Path
from typing import List, Dict, Any, Optional

from dotenv import load_dotenv
from openai import OpenAI

from embeddings import EmbeddingModel, load_vectors, search_similar
from ingest import load_chunks


# Load environment variables
load_dotenv()


class TraditionalRAG:
    """Traditional RAG system using vector similarity search."""
    
    def __init__(
        self,
        chunks_path: Optional[Path] = None,
        vectors_path: Optional[Path] = None,
        model_name: str = 'all-MiniLM-L6-v2'
    ):
        """
        Initialize the Traditional RAG system.
        
        Args:
            chunks_path: Path to chunks.json
            vectors_path: Path to vectors.json
            model_name: Sentence transformer model name
        """
        base_dir = Path(__file__).parent.parent
        self.chunks_path = chunks_path or base_dir / 'data' / 'chunks.json'
        self.vectors_path = vectors_path or base_dir / 'data' / 'vectors.json'
        
        # Load data
        self.chunks = load_chunks(self.chunks_path)
        self.chunk_map = {chunk['id']: chunk for chunk in self.chunks}
        
        self.vector_data = load_vectors(self.vectors_path)
        if self.vector_data is None:
            raise FileNotFoundError(f"Vectors not found at {self.vectors_path}. Run embeddings.py first.")
        
        # Initialize embedding model
        self.embedding_model = EmbeddingModel(model_name)
        
        # Initialize OpenAI client
        api_key = os.getenv('LLM_KEY') or os.getenv('OPENAI_API_KEY')
        if not api_key:
            raise ValueError("No API key found. Set LLM_KEY or OPENAI_API_KEY in .env")
        self.llm_client = OpenAI(api_key=api_key)
    
    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Retrieve relevant chunks for a query.
        
        Args:
            query: User query
            top_k: Number of chunks to retrieve
            
        Returns:
            List of chunk dicts with similarity scores
        """
        results = search_similar(
            query=query,
            model=self.embedding_model,
            vector_data=self.vector_data,
            top_k=top_k
        )
        
        # Enrich with chunk content
        enriched = []
        for result in results:
            chunk = self.chunk_map.get(result['chunk_id'])
            if chunk:
                enriched.append({
                    **chunk,
                    'similarity': result['similarity']
                })
        
        return enriched
    
    def generate_response(
        self,
        query: str,
        context_chunks: List[Dict[str, Any]],
        model: str = 'gpt-4o-mini'
    ) -> Dict[str, Any]:
        """
        Generate a response using the LLM with retrieved context.
        
        Args:
            query: User query
            context_chunks: Retrieved chunks for context
            model: OpenAI model to use
            
        Returns:
            Dict with response and metadata
        """
        # Build context string
        context_parts = []
        for i, chunk in enumerate(context_chunks, 1):
            context_parts.append(f"[{i}] (Source: {chunk['source']})\n{chunk['content']}")
        
        context = "\n\n".join(context_parts)
        
        # Build prompt
        system_prompt = """You are a helpful assistant that answers questions based on the provided context.
Use ONLY the information from the context to answer. If the context doesn't contain enough information, say so.
Be concise but thorough. Cite the source numbers [1], [2], etc. when using information from the context."""
        
        user_prompt = f"""Context:
{context}

Question: {query}

Answer based on the context above:"""
        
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
        top_k: int = 5,
        model: str = 'gpt-4o-mini'
    ) -> Dict[str, Any]:
        """
        Full RAG pipeline: retrieve and generate.
        
        Args:
            question: User question
            top_k: Number of chunks to retrieve
            model: LLM model to use
            
        Returns:
            Dict with answer, retrieved chunks, and metadata
        """
        # Retrieve
        start_time = time.time()
        retrieved_chunks = self.retrieve(question, top_k=top_k)
        retrieval_time = time.time() - start_time
        
        # Generate
        response = self.generate_response(question, retrieved_chunks, model=model)
        
        return {
            'question': question,
            'answer': response['answer'],
            'retrieved_chunks': retrieved_chunks,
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
    """Demo of Traditional RAG system."""
    print("=" * 50)
    print("Traditional RAG System")
    print("=" * 50)
    
    try:
        rag = TraditionalRAG()
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please run ingest.py and embeddings.py first.")
        return
    
    print(f"\nLoaded {len(rag.chunks)} chunks")
    print(f"Vector dimension: {rag.vector_data['dimension']}")
    
    # Demo query
    demo_query = "What is the main topic of these documents?"
    print(f"\nDemo Query: {demo_query}")
    print("-" * 50)
    
    result = rag.query(demo_query)
    
    print(f"\nAnswer: {result['answer']}")
    print(f"\nRetrieved {len(result['retrieved_chunks'])} chunks:")
    for chunk in result['retrieved_chunks']:
        print(f"  - [{chunk['id']}] {chunk['source']} (sim: {chunk['similarity']:.3f})")
    print(f"\nTimings:")
    print(f"  Retrieval: {result['retrieval_time_seconds']:.3f}s")
    print(f"  Generation: {result['generation_time_seconds']:.3f}s")
    print(f"  Total: {result['total_time_seconds']:.3f}s")
    print(f"Tokens used: {result['tokens']['total']}")


if __name__ == '__main__':
    main()
