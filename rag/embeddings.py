"""
Embedding management for RAG pipeline
"""

import asyncio
import hashlib
from typing import List, Dict, Any, Optional, Union
import numpy as np
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings as ChromaSettings

from core.config import settings
from core.exceptions import RAGError


class EmbeddingManager:
    """Manages embeddings for document retrieval"""
    
    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or settings.embedding_model
        self.model: Optional[SentenceTransformer] = None
        self.embedding_dimension = None
        self._initialized = False
    
    async def initialize(self) -> None:
        """Initialize the embedding model"""
        try:
            if not self._initialized:
                # Load sentence transformer model
                self.model = SentenceTransformer(self.model_name)
                self.embedding_dimension = self.model.get_sentence_embedding_dimension()
                self._initialized = True
        except Exception as e:
            raise RAGError(f"Failed to initialize embedding model {self.model_name}: {str(e)}")
    
    async def embed_text(self, text: str) -> List[float]:
        """Embed a single text"""
        try:
            await self.initialize()
            
            # Use asyncio to run blocking operation in thread pool
            loop = asyncio.get_event_loop()
            embedding = await loop.run_in_executor(
                None, 
                self.model.encode, 
                text
            )
            
            return embedding.tolist()
        except Exception as e:
            raise RAGError(f"Failed to embed text: {str(e)}")
    
    async def embed_texts(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        """Embed multiple texts"""
        try:
            await self.initialize()
            
            all_embeddings = []
            
            # Process in batches to avoid memory issues
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                
                loop = asyncio.get_event_loop()
                batch_embeddings = await loop.run_in_executor(
                    None,
                    self.model.encode,
                    batch
                )
                
                all_embeddings.extend(batch_embeddings.tolist())
            
            return all_embeddings
        except Exception as e:
            raise RAGError(f"Failed to embed texts: {str(e)}")
    
    async def embed_query(self, query: str) -> List[float]:
        """Embed a query for retrieval"""
        return await self.embed_text(query)
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings"""
        if not self.embedding_dimension:
            raise RAGError("Embedding model not initialized")
        return self.embedding_dimension
    
    async def compute_similarity(self, embedding1: List[float], embedding2: List[float]) -> float:
        """Compute cosine similarity between two embeddings"""
        try:
            # Convert to numpy arrays
            vec1 = np.array(embedding1)
            vec2 = np.array(embedding2)
            
            # Compute cosine similarity
            dot_product = np.dot(vec1, vec2)
            norm1 = np.linalg.norm(vec1)
            norm2 = np.linalg.norm(vec2)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            similarity = dot_product / (norm1 * norm2)
            return float(similarity)
        except Exception as e:
            raise RAGError(f"Failed to compute similarity: {str(e)}")
    
    async def find_most_similar(self, query_embedding: List[float], 
                               document_embeddings: List[List[float]], 
                               top_k: int = 5) -> List[tuple]:
        """Find most similar documents to query"""
        try:
            similarities = []
            
            for i, doc_embedding in enumerate(document_embeddings):
                similarity = await self.compute_similarity(query_embedding, doc_embedding)
                similarities.append((i, similarity))
            
            # Sort by similarity (descending)
            similarities.sort(key=lambda x: x[1], reverse=True)
            
            # Return top_k results
            return similarities[:top_k]
        except Exception as e:
            raise RAGError(f"Failed to find most similar documents: {str(e)}")
    
    def get_text_hash(self, text: str) -> str:
        """Generate hash for text caching"""
        return hashlib.md5(text.encode()).hexdigest()
    
    async def embed_with_cache(self, text: str, cache: Optional[Dict[str, List[float]]] = None) -> List[float]:
        """Embed text with caching support"""
        if cache:
            text_hash = self.get_text_hash(text)
            if text_hash in cache:
                return cache[text_hash]
        
        embedding = await self.embed_text(text)
        
        if cache:
            text_hash = self.get_text_hash(text)
            cache[text_hash] = embedding
        
        return embedding
    
    def health_check(self) -> Dict[str, Any]:
        """Health check for embedding manager"""
        return {
            'initialized': self._initialized,
            'model_name': self.model_name,
            'embedding_dimension': self.embedding_dimension,
            'model_loaded': self.model is not None
        }


class ChromaEmbeddingFunction:
    """ChromaDB embedding function wrapper"""
    
    def __init__(self, embedding_manager: EmbeddingManager):
        self.embedding_manager = embedding_manager
    
    def __call__(self, input: List[str]) -> List[List[float]]:
        """ChromaDB embedding function interface"""
        # This needs to be synchronous for ChromaDB
        # We'll run the async method in a new event loop
        try:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            embeddings = loop.run_until_complete(
                self.embedding_manager.embed_texts(input)
            )
            loop.close()
            return embeddings
        except Exception as e:
            raise RAGError(f"Chroma embedding function failed: {str(e)}")
