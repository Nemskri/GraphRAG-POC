"""
Embedding generation for Traditional RAG pipeline.
Uses sentence-transformers for local embeddings.
"""

import json
import os
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np
from dotenv import load_dotenv

# Load env and set HF token if available
load_dotenv()
if os.getenv('HF_TOKEN'):
    os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '0'
    os.environ['HUGGING_FACE_HUB_TOKEN'] = os.getenv('HF_TOKEN')


class EmbeddingModel:
    """Wrapper for sentence-transformers embedding model."""
    
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        """
        Initialize the embedding model.
        
        Args:
            model_name: Name of the sentence-transformer model
        """
        from sentence_transformers import SentenceTransformer
        print(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name
        self.dimension = self.model.get_sentence_embedding_dimension()
        print(f"Model loaded. Embedding dimension: {self.dimension}")
    
    def embed(self, texts: List[str], show_progress: bool = True) -> np.ndarray:
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts: List of text strings to embed
            show_progress: Whether to show progress bar
            
        Returns:
            NumPy array of shape (len(texts), dimension)
        """
        embeddings = self.model.encode(
            texts,
            show_progress_bar=show_progress,
            convert_to_numpy=True
        )
        return embeddings
    
    def embed_single(self, text: str) -> np.ndarray:
        """Embed a single text string."""
        return self.model.encode(text, convert_to_numpy=True)


def generate_embeddings(
    chunks: List[Dict[str, Any]],
    model: EmbeddingModel
) -> Dict[str, Any]:
    """
    Generate embeddings for all chunks.
    
    Args:
        chunks: List of chunk dicts with 'content' key
        model: EmbeddingModel instance
        
    Returns:
        Dict with embeddings and metadata
    """
    texts = [chunk['content'] for chunk in chunks]
    
    print(f"\nGenerating embeddings for {len(texts)} chunks...")
    embeddings = model.embed(texts)
    
    return {
        'model_name': model.model_name,
        'dimension': model.dimension,
        'num_embeddings': len(embeddings),
        'embeddings': embeddings.tolist(),  # Convert to list for JSON serialization
        'chunk_ids': [chunk['id'] for chunk in chunks]
    }


def save_vectors(vector_data: Dict[str, Any], output_path: Path) -> None:
    """Save vector data to JSON file."""
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(vector_data, f)
    print(f"Saved embeddings to {output_path}")


def load_vectors(vectors_path: Path) -> Optional[Dict[str, Any]]:
    """Load vector data from JSON file."""
    if not vectors_path.exists():
        return None
    with open(vectors_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    # Convert embeddings back to numpy array
    data['embeddings'] = np.array(data['embeddings'])
    return data


def cosine_similarity(query_embedding: np.ndarray, embeddings: np.ndarray) -> np.ndarray:
    """
    Compute cosine similarity between query and all embeddings.
    
    Args:
        query_embedding: 1D array of query embedding
        embeddings: 2D array of document embeddings
        
    Returns:
        1D array of similarity scores
    """
    # Normalize query
    query_norm = query_embedding / np.linalg.norm(query_embedding)
    
    # Normalize embeddings
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings_norm = embeddings / norms
    
    # Compute cosine similarity
    similarities = np.dot(embeddings_norm, query_norm)
    
    return similarities


def search_similar(
    query: str,
    model: EmbeddingModel,
    vector_data: Dict[str, Any],
    top_k: int = 5
) -> List[Dict[str, Any]]:
    """
    Search for most similar chunks to a query.
    
    Args:
        query: Query string
        model: EmbeddingModel instance
        vector_data: Loaded vector data dict
        top_k: Number of results to return
        
    Returns:
        List of dicts with chunk_id and similarity score
    """
    # Embed query
    query_embedding = model.embed_single(query)
    
    # Get embeddings
    embeddings = vector_data['embeddings']
    if isinstance(embeddings, list):
        embeddings = np.array(embeddings)
    
    # Compute similarities
    similarities = cosine_similarity(query_embedding, embeddings)
    
    # Get top-k indices
    top_indices = np.argsort(similarities)[::-1][:top_k]
    
    # Build results
    results = []
    chunk_ids = vector_data['chunk_ids']
    for idx in top_indices:
        results.append({
            'chunk_id': chunk_ids[idx],
            'similarity': float(similarities[idx])
        })
    
    return results


def main():
    """Main embedding generation pipeline."""
    # Define paths
    base_dir = Path(__file__).parent.parent
    chunks_path = base_dir / 'data' / 'chunks.json'
    vectors_path = base_dir / 'data' / 'vectors.json'
    
    print("=" * 50)
    print("Embedding Generation Pipeline")
    print("=" * 50)
    
    # Load chunks
    if not chunks_path.exists():
        print(f"Error: {chunks_path} not found.")
        print("Please run ingest.py first.")
        return
    
    with open(chunks_path, 'r', encoding='utf-8') as f:
        chunks = json.load(f)
    
    print(f"Loaded {len(chunks)} chunks")
    
    # Initialize model
    model = EmbeddingModel()
    
    # Generate embeddings
    vector_data = generate_embeddings(chunks, model)
    
    # Save vectors
    save_vectors(vector_data, vectors_path)
    
    print("\n" + "=" * 50)
    print("Summary")
    print("=" * 50)
    print(f"Model: {vector_data['model_name']}")
    print(f"Dimension: {vector_data['dimension']}")
    print(f"Embeddings: {vector_data['num_embeddings']}")


if __name__ == '__main__':
    main()
