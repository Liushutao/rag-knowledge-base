"""
Embedding Service - Generate text embeddings using OpenAI API
Author: Liushutao
"""

import openai
from typing import List
import numpy as np


class EmbeddingService:
    """Service for generating text embeddings"""
    
    def __init__(self, api_key: str, model: str = "text-embedding-ada-002"):
        self.client = openai.OpenAI(api_key=api_key) if api_key else None
        self.model = model
    
    def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts: List of text strings to embed
            
        Returns:
            List of embedding vectors
        """
        if not self.client:
            # Return mock embeddings for testing without API key
            return [self._mock_embedding(text) for text in texts]
        
        try:
            response = self.client.embeddings.create(
                model=self.model,
                input=texts
            )
            return [item.embedding for item in response.data]
        except Exception as e:
            print(f"Error generating embeddings: {e}")
            return [self._mock_embedding(text) for text in texts]
    
    def _mock_embedding(self, text: str) -> List[float]:
        """Generate a mock embedding for testing purposes"""
        # Create a deterministic fake embedding based on text hash
        import hashlib
        hash_digest = hashlib.md5(text.encode()).digest()
        # Normalize to unit vector
        vec = np.frombuffer(hash_digest, dtype=np.float32)[:32]
        if len(vec) < 32:
            vec = np.pad(vec, (0, 32 - len(vec)))
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec.tolist()
