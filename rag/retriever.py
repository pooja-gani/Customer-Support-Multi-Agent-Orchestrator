"""
Document retriever for RAG pipeline
"""

import asyncio
from typing import List, Dict, Any, Optional, Union, Tuple
import re
from dataclasses import dataclass

from core.config import settings
from core.exceptions import RAGError
from rag.document_store import DocumentStore
from rag.embeddings import EmbeddingManager


@dataclass
class RetrievedDocument:
    """Retrieved document with metadata"""
    id: str
    content: str
    metadata: Dict[str, Any]
    similarity_score: float
    relevance_score: Optional[float] = None
    excerpt: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            'id': self.id,
            'content': self.content,
            'metadata': self.metadata,
            'similarity_score': self.similarity_score,
            'relevance_score': self.relevance_score,
            'excerpt': self.excerpt
        }


class DocumentRetriever:
    """Advanced document retriever with multiple strategies"""
    
    def __init__(self, document_store: DocumentStore):
        self.document_store = document_store
        self.embedding_manager = document_store.embedding_manager
        self.max_retrieved_docs = settings.max_retrieved_docs
        self.similarity_threshold = 0.3
        self.rerank_enabled = True
    
    async def retrieve(self, 
                      query: str,
                      n_results: int = 5,
                      filters: Optional[Dict[str, Any]] = None,
                      search_strategy: str = "semantic") -> List[RetrievedDocument]:
        """Retrieve documents using specified strategy"""
        try:
            if search_strategy == "semantic":
                return await self._semantic_search(query, n_results, filters)
            elif search_strategy == "hybrid":
                return await self._hybrid_search(query, n_results, filters)
            elif search_strategy == "keyword":
                return await self._keyword_search(query, n_results, filters)
            else:
                raise RAGError(f"Unknown search strategy: {search_strategy}")
        except Exception as e:
            raise RAGError(f"Failed to retrieve documents: {str(e)}")
    
    async def _semantic_search(self, 
                              query: str,
                              n_results: int,
                              filters: Optional[Dict[str, Any]]) -> List[RetrievedDocument]:
        """Semantic search using embeddings"""
        try:
            # Query document store
            results = await self.document_store.query_documents(
                query=query,
                n_results=n_results,
                where=filters
            )
            
            # Convert to RetrievedDocument objects
            retrieved_docs = []
            for result in results['results']:
                doc = RetrievedDocument(
                    id=result['id'],
                    content=result['document'],
                    metadata=result['metadata'],
                    similarity_score=result['similarity']
                )
                retrieved_docs.append(doc)
            
            # Apply reranking if enabled
            if self.rerank_enabled:
                retrieved_docs = await self._rerank_documents(query, retrieved_docs)
            
            # Filter by similarity threshold
            filtered_docs = [
                doc for doc in retrieved_docs 
                if doc.similarity_score >= self.similarity_threshold
            ]
            
            return filtered_docs[:n_results]
        except Exception as e:
            raise RAGError(f"Semantic search failed: {str(e)}")
    
    async def _hybrid_search(self, 
                           query: str,
                           n_results: int,
                           filters: Optional[Dict[str, Any]]) -> List[RetrievedDocument]:
        """Hybrid search combining semantic and keyword search"""
        try:
            # Get semantic results
            semantic_docs = await self._semantic_search(query, n_results * 2, filters)
            
            # Get keyword results
            keyword_docs = await self._keyword_search(query, n_results * 2, filters)
            
            # Combine and deduplicate
            all_docs = {}
            
            # Add semantic results
            for doc in semantic_docs:
                all_docs[doc.id] = doc
            
            # Add keyword results (update if better score)
            for doc in keyword_docs:
                if doc.id not in all_docs or doc.similarity_score > all_docs[doc.id].similarity_score:
                    all_docs[doc.id] = doc
            
            # Sort by combined score
            combined_docs = list(all_docs.values())
            combined_docs.sort(key=lambda x: x.similarity_score, reverse=True)
            
            return combined_docs[:n_results]
        except Exception as e:
            raise RAGError(f"Hybrid search failed: {str(e)}")
    
    async def _keyword_search(self, 
                             query: str,
                             n_results: int,
                             filters: Optional[Dict[str, Any]]) -> List[RetrievedDocument]:
        """Keyword-based search"""
        try:
            # Extract keywords from query
            keywords = self._extract_keywords(query)
            
            if not keywords:
                return []
            
            # Search for documents containing keywords
            all_docs = []
            
            for keyword in keywords:
                # Use where_document to search for keyword in content
                where_document = {"$contains": keyword}
                
                results = await self.document_store.query_documents(
                    query=keyword,  # Use keyword as query for basic semantic matching
                    n_results=n_results,
                    where=filters,
                    where_document=where_document
                )
                
                for result in results['results']:
                    # Calculate keyword-based similarity score
                    keyword_score = self._calculate_keyword_similarity(query, result['document'])
                    
                    doc = RetrievedDocument(
                        id=result['id'],
                        content=result['document'],
                        metadata=result['metadata'],
                        similarity_score=keyword_score
                    )
                    all_docs.append(doc)
            
            # Remove duplicates and sort
            unique_docs = {}
            for doc in all_docs:
                if doc.id not in unique_docs or doc.similarity_score > unique_docs[doc.id].similarity_score:
                    unique_docs[doc.id] = doc
            
            final_docs = list(unique_docs.values())
            final_docs.sort(key=lambda x: x.similarity_score, reverse=True)
            
            return final_docs[:n_results]
        except Exception as e:
            raise RAGError(f"Keyword search failed: {str(e)}")
    
    def _extract_keywords(self, query: str) -> List[str]:
        """Extract keywords from query"""
        try:
            # Simple keyword extraction - remove stopwords and get important terms
            stopwords = {
                'the', 'is', 'at', 'which', 'on', 'a', 'an', 'as', 'are', 'was', 'were',
                'been', 'be', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
                'could', 'should', 'may', 'might', 'must', 'can', 'shall', 'to', 'of',
                'in', 'for', 'with', 'by', 'from', 'about', 'into', 'through', 'during',
                'before', 'after', 'above', 'below', 'up', 'down', 'out', 'off', 'over',
                'under', 'again', 'further', 'then', 'once', 'i', 'you', 'he', 'she',
                'it', 'we', 'they', 'what', 'which', 'who', 'when', 'where', 'why',
                'how', 'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other',
                'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so',
                'than', 'too', 'very', 'just', 'my', 'your', 'his', 'her', 'its',
                'our', 'their'
            }
            
            # Clean and tokenize
            words = re.findall(r'\b\w+\b', query.lower())
            keywords = [word for word in words if word not in stopwords and len(word) > 2]
            
            # Return unique keywords
            return list(set(keywords))
        except Exception:
            # Fallback to simple split
            return query.split()
    
    def _calculate_keyword_similarity(self, query: str, document: str) -> float:
        """Calculate keyword-based similarity score"""
        try:
            query_keywords = set(self._extract_keywords(query.lower()))
            doc_keywords = set(self._extract_keywords(document.lower()))
            
            if not query_keywords:
                return 0.0
            
            # Calculate Jaccard similarity
            intersection = query_keywords.intersection(doc_keywords)
            union = query_keywords.union(doc_keywords)
            
            if not union:
                return 0.0
            
            return len(intersection) / len(union)
        except Exception:
            return 0.0
    
    async def _rerank_documents(self, query: str, documents: List[RetrievedDocument]) -> List[RetrievedDocument]:
        """Rerank documents based on query relevance"""
        try:
            # Get query embedding
            query_embedding = await self.embedding_manager.embed_query(query)
            
            # Calculate relevance scores for each document
            for doc in documents:
                # Get document embedding
                doc_embedding = await self.embedding_manager.embed_text(doc.content)
                
                # Calculate semantic similarity
                semantic_sim = await self.embedding_manager.compute_similarity(
                    query_embedding, doc_embedding
                )
                
                # Calculate keyword overlap
                keyword_sim = self._calculate_keyword_similarity(query, doc.content)
                
                # Combine scores (weighted average)
                doc.relevance_score = 0.7 * semantic_sim + 0.3 * keyword_sim
            
            # Sort by relevance score
            documents.sort(key=lambda x: x.relevance_score or 0, reverse=True)
            
            return documents
        except Exception as e:
            # If reranking fails, return original order
            return documents
    
    async def retrieve_with_context(self, 
                                   query: str,
                                   n_results: int = 5,
                                   context_window: int = 500) -> List[Dict[str, Any]]:
        """Retrieve documents with context windows"""
        try:
            # Get base documents
            docs = await self.retrieve(query, n_results)
            
            # Add context windows
            contextualized_docs = []
            
            for doc in docs:
                # Create excerpt around relevant content
                excerpt = self._create_excerpt(doc.content, query, context_window)
                
                contextualized_doc = doc.to_dict()
                contextualized_doc['excerpt'] = excerpt
                contextualized_docs.append(contextualized_doc)
            
            return contextualized_docs
        except Exception as e:
            raise RAGError(f"Failed to retrieve with context: {str(e)}")
    
    def _create_excerpt(self, content: str, query: str, window_size: int) -> str:
        """Create excerpt around query terms"""
        try:
            # Find best match location
            query_terms = self._extract_keywords(query.lower())
            content_lower = content.lower()
            
            best_start = 0
            best_score = 0
            
            for term in query_terms:
                index = content_lower.find(term)
                if index != -1:
                    # Score based on position and term importance
                    score = 1.0 / (abs(index - len(content) // 2) + 1)
                    if score > best_score:
                        best_score = score
                        best_start = max(0, index - window_size // 2)
            
            # Extract excerpt
            start = max(0, best_start)
            end = min(len(content), start + window_size)
            
            excerpt = content[start:end]
            
            # Add ellipsis if truncated
            if start > 0:
                excerpt = "..." + excerpt
            if end < len(content):
                excerpt = excerpt + "..."
            
            return excerpt
        except Exception:
            # Fallback to first part of content
            return content[:window_size] + ("..." if len(content) > window_size else "")
    
    async def retrieve_by_category(self, 
                                  query: str,
                                  category: str,
                                  n_results: int = 5) -> List[RetrievedDocument]:
        """Retrieve documents from specific category"""
        try:
            filters = {"category": category}
            return await self.retrieve(query, n_results, filters)
        except Exception as e:
            raise RAGError(f"Failed to retrieve by category {category}: {str(e)}")
    
    async def retrieve_similar_documents(self, 
                                       doc_id: str,
                                       n_results: int = 5) -> List[RetrievedDocument]:
        """Retrieve documents similar to a given document"""
        try:
            # Get the reference document
            ref_doc = await self.document_store.get_document_by_id(doc_id)
            if not ref_doc:
                return []
            
            # Use the document content as query
            return await self.retrieve(ref_doc['document'], n_results)
        except Exception as e:
            raise RAGError(f"Failed to retrieve similar documents: {str(e)}")
    
    async def get_retrieval_stats(self) -> Dict[str, Any]:
        """Get retrieval statistics"""
        try:
            collection_stats = await self.document_store.get_collection_stats()
            
            return {
                'max_retrieved_docs': self.max_retrieved_docs,
                'similarity_threshold': self.similarity_threshold,
                'rerank_enabled': self.rerank_enabled,
                'collection_stats': collection_stats,
                'embedding_dimension': self.embedding_manager.get_embedding_dimension()
            }
        except Exception as e:
            raise RAGError(f"Failed to get retrieval stats: {str(e)}")
    
    def update_config(self, 
                     max_retrieved_docs: Optional[int] = None,
                     similarity_threshold: Optional[float] = None,
                     rerank_enabled: Optional[bool] = None) -> None:
        """Update retriever configuration"""
        if max_retrieved_docs is not None:
            self.max_retrieved_docs = max_retrieved_docs
        if similarity_threshold is not None:
            self.similarity_threshold = similarity_threshold
        if rerank_enabled is not None:
            self.rerank_enabled = rerank_enabled
