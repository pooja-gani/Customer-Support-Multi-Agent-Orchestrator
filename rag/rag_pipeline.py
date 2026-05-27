"""
Main RAG pipeline for Customer Support Squad
"""

import asyncio
from typing import List, Dict, Any, Optional, Union
import json

from core.config import settings
from core.exceptions import RAGError
from schemas.tool_schemas import TechSupportQuery, TechSupportResult
from rag.document_store import DocumentStore
from rag.embeddings import EmbeddingManager
from rag.retriever import DocumentRetriever
from rag.documents import DocumentManager


class RAGPipeline:
    """Complete RAG pipeline for tech support"""
    
    def __init__(self, 
                 collection_name: str = "tech_support_docs",
                 persist_directory: Optional[str] = None):
        self.document_store = DocumentStore(collection_name, persist_directory)
        self.retriever = DocumentRetriever(self.document_store)
        self.document_manager = DocumentManager(self.document_store)
        self._initialized = False
    
    async def initialize(self) -> None:
        """Initialize the RAG pipeline"""
        try:
            if not self._initialized:
                # Initialize document store
                await self.document_store.initialize()
                
                # Add sample documents if collection is empty
                stats = await self.document_store.get_collection_stats()
                if stats['total_documents'] == 0:
                    await self.document_manager.add_sample_documents()
                
                self._initialized = True
        except Exception as e:
            raise RAGError(f"Failed to initialize RAG pipeline: {str(e)}")
    
    async def query(self, 
                   query: str,
                   n_results: int = 5,
                   category: Optional[str] = None,
                   search_strategy: str = "semantic",
                   include_context: bool = True) -> TechSupportResult:
        """Query the RAG pipeline"""
        try:
            await self.initialize()
            
            # Prepare filters
            filters = {"category": category} if category else None
            
            # Retrieve documents
            if include_context:
                retrieved_docs = await self.retriever.retrieve_with_context(
                    query=query,
                    n_results=n_results,
                    filters=filters
                )
            else:
                docs = await self.retriever.retrieve(
                    query=query,
                    n_results=n_results,
                    filters=filters,
                    search_strategy=search_strategy
                )
                retrieved_docs = [doc.to_dict() for doc in docs]
            
            # Generate response
            response = await self._generate_response(query, retrieved_docs)
            
            return response
        except Exception as e:
            raise RAGError(f"RAG query failed: {str(e)}")
    
    async def _generate_response(self, 
                                query: str, 
                                retrieved_docs: List[Dict[str, Any]]) -> TechSupportResult:
        """Generate response from retrieved documents"""
        try:
            if not retrieved_docs:
                return TechSupportResult(
                    answer="I couldn't find specific information about your query in our knowledge base. Please contact our support team for more personalized assistance.",
                    confidence=0.0,
                    sources=[],
                    citations=[],
                    related_topics=[],
                    follow_up_questions=[
                        "Could you provide more details about your issue?",
                        "What specific error message are you seeing?",
                        "What steps have you already tried?"
                    ]
                )
            
            # Calculate overall confidence
            confidence_scores = [doc.get('similarity_score', 0) for doc in retrieved_docs]
            overall_confidence = max(confidence_scores) if confidence_scores else 0.0
            
            # Extract relevant information
            sources = []
            citations = []
            answer_parts = []
            
            for i, doc in enumerate(retrieved_docs):
                similarity = doc.get('similarity_score', 0)
                content = doc.get('excerpt', doc.get('content', ''))
                metadata = doc.get('metadata', {})
                
                if similarity > 0.3:  # Only use relevant documents
                    # Add to answer
                    if content:
                        answer_parts.append(f"From {metadata.get('section_title', 'Documentation')}:\n{content}")
                    
                    # Add source information
                    source_info = {
                        'id': doc.get('id', f'doc_{i}'),
                        'title': metadata.get('section_title', 'Unknown'),
                        'category': metadata.get('category', 'general'),
                        'similarity': similarity
                    }
                    sources.append(source_info)
                    
                    # Add citation
                    citation = f"[{i+1}] {metadata.get('section_title', 'Documentation')} ({metadata.get('category', 'general')})"
                    citations.append(citation)
            
            # Generate comprehensive answer
            if answer_parts:
                answer = "Based on our documentation, here's what I found:\n\n"
                answer += "\n\n".join(answer_parts[:3])  # Limit to top 3 results
                
                # Add citations
                if citations:
                    answer += f"\n\nSources:\n" + "\n".join(citations)
            else:
                answer = "I found some related documents, but they may not directly answer your question. Please try rephrasing your query or contact our support team."
            
            # Extract related topics
            related_topics = self._extract_related_topics(retrieved_docs)
            
            # Generate follow-up questions
            follow_up_questions = self._generate_follow_up_questions(query, retrieved_docs)
            
            # Check if escalation is needed
            requires_escalation = overall_confidence < 0.5 or len(retrieved_docs) == 0
            escalation_reason = "Low confidence in retrieved information" if overall_confidence < 0.5 else "No relevant information found"
            
            return TechSupportResult(
                answer=answer,
                confidence=overall_confidence,
                sources=sources,
                citations=citations,
                related_topics=related_topics,
                follow_up_questions=follow_up_questions,
                requires_escalation=requires_escalation,
                escalation_reason=escalation_reason if requires_escalation else None
            )
        except Exception as e:
            raise RAGError(f"Failed to generate response: {str(e)}")
    
    def _extract_related_topics(self, retrieved_docs: List[Dict[str, Any]]) -> List[str]:
        """Extract related topics from retrieved documents"""
        try:
            topics = set()
            
            for doc in retrieved_docs:
                metadata = doc.get('metadata', {})
                
                # Add category
                category = metadata.get('category')
                if category:
                    topics.add(category)
                
                # Add section title keywords
                title = metadata.get('section_title', '')
                if title:
                    # Extract keywords from title
                    keywords = title.lower().split()
                    topics.update([kw for kw in keywords if len(kw) > 3])
            
            return list(topics)[:5]  # Limit to 5 topics
        except Exception:
            return []
    
    def _generate_follow_up_questions(self, 
                                     query: str, 
                                     retrieved_docs: List[Dict[str, Any]]) -> List[str]:
        """Generate relevant follow-up questions"""
        try:
            questions = []
            
            # General follow-up questions
            general_questions = [
                "Would you like more detailed information about any specific aspect?",
                "Have you tried the suggested solutions?",
                "What specific error messages are you seeing?",
                "What steps have you already taken to resolve this issue?"
            ]
            
            # Context-specific questions based on retrieved docs
            categories = set()
            for doc in retrieved_docs:
                category = doc.get('metadata', {}).get('category')
                if category:
                    categories.add(category)
            
            if 'installation' in categories:
                questions.extend([
                    "What operating system are you using?",
                    "What version of the product are you trying to install?",
                    "Are you seeing any specific error messages during installation?"
                ])
            
            if 'troubleshooting' in categories:
                questions.extend([
                    "When did this issue start occurring?",
                    "Has anything changed recently in your system?",
                    "Can you reproduce the issue consistently?"
                ])
            
            if 'configuration' in categories:
                questions.extend([
                    "What configuration changes have you made?",
                    "Are you using the default configuration file?",
                    "What environment are you configuring (development/production)?"
                ])
            
            # Combine and limit
            all_questions = general_questions + questions
            return all_questions[:4]  # Limit to 4 questions
        except Exception:
            return ["Would you like more specific assistance with this issue?"]
    
    async def search_by_category(self, 
                                query: str,
                                category: str,
                                n_results: int = 5) -> TechSupportResult:
        """Search within a specific category"""
        return await self.query(
            query=query,
            n_results=n_results,
            category=category,
            search_strategy="semantic"
        )
    
    async def get_faq_answer(self, question: str) -> TechSupportResult:
        """Get answer for FAQ-style questions"""
        return await self.query(
            query=question,
            category="faq",
            n_results=3,
            search_strategy="hybrid"
        )
    
    async def get_troubleshooting_help(self, issue_description: str) -> TechSupportResult:
        """Get troubleshooting help"""
        return await self.query(
            query=issue_description,
            category="troubleshooting",
            n_results=5,
            search_strategy="hybrid"
        )
    
    async def get_installation_help(self, install_question: str) -> TechSupportResult:
        """Get installation help"""
        return await self.query(
            query=install_question,
            category="installation",
            n_results=3,
            search_strategy="semantic"
        )
    
    async def get_configuration_help(self, config_question: str) -> TechSupportResult:
        """Get configuration help"""
        return await self.query(
            query=config_question,
            category="configuration",
            n_results=3,
            search_strategy="semantic"
        )
    
    async def add_document(self, 
                          content: str,
                          metadata: Dict[str, Any]) -> str:
        """Add a single document to the RAG pipeline"""
        try:
            await self.initialize()
            
            # Process document
            processed_docs = await self.document_manager._process_documents([{
                'content': content,
                'metadata': metadata
            }])
            
            if processed_docs:
                documents = [doc['content'] for doc in processed_docs]
                metadatas = [doc['metadata'] for doc in processed_docs]
                
                added_ids = await self.document_store.add_documents(
                    documents=documents,
                    metadatas=metadatas
                )
                
                return added_ids[0] if added_ids else None
            else:
                return None
        except Exception as e:
            raise RAGError(f"Failed to add document: {str(e)}")
    
    async def update_document(self, 
                            doc_id: str,
                            content: Optional[str] = None,
                            metadata: Optional[Dict[str, Any]] = None) -> bool:
        """Update an existing document"""
        try:
            await self.initialize()
            return await self.document_store.update_document(doc_id, content, metadata)
        except Exception as e:
            raise RAGError(f"Failed to update document: {str(e)}")
    
    async def delete_document(self, doc_id: str) -> bool:
        """Delete a document"""
        try:
            await self.initialize()
            deleted_count = await self.document_store.delete_documents(ids=[doc_id])
            return deleted_count > 0
        except Exception as e:
            raise RAGError(f"Failed to delete document: {str(e)}")
    
    async def get_pipeline_stats(self) -> Dict[str, Any]:
        """Get comprehensive pipeline statistics"""
        try:
            await self.initialize()
            
            collection_stats = await self.document_store.get_collection_stats()
            retrieval_stats = await self.retriever.get_retrieval_stats()
            categories = await self.document_manager.get_document_categories()
            
            return {
                'collection_stats': collection_stats,
                'retrieval_stats': retrieval_stats,
                'available_categories': categories,
                'pipeline_initialized': self._initialized,
                'embedding_model': settings.embedding_model,
                'chunk_size': settings.chunk_size,
                'chunk_overlap': settings.chunk_overlap
            }
        except Exception as e:
            raise RAGError(f"Failed to get pipeline stats: {str(e)}")
    
    async def health_check(self) -> Dict[str, Any]:
        """Comprehensive health check"""
        try:
            await self.initialize()
            
            # Check document store
            document_store_health = self.document_store.health_check()
            
            # Check embedding manager
            embedding_health = self.document_store.embedding_manager.health_check()
            
            # Test basic query
            try:
                test_result = await self.query("test query", n_results=1)
                query_health = {'status': 'healthy', 'test_success': True}
            except Exception as e:
                query_health = {'status': 'unhealthy', 'test_success': False, 'error': str(e)}
            
            # Get stats
            try:
                stats = await self.get_pipeline_stats()
                stats_health = {'status': 'healthy', 'stats_available': True}
            except Exception as e:
                stats_health = {'status': 'unhealthy', 'stats_available': False, 'error': str(e)}
            
            overall_status = 'healthy'
            if (document_store_health.get('initialized') == False or 
                embedding_health.get('initialized') == False or
                query_health.get('status') != 'healthy'):
                overall_status = 'unhealthy'
            
            return {
                'overall_status': overall_status,
                'document_store': document_store_health,
                'embedding_manager': embedding_health,
                'query_function': query_health,
                'stats_function': stats_health,
                'pipeline_initialized': self._initialized
            }
        except Exception as e:
            return {
                'overall_status': 'error',
                'error': str(e),
                'pipeline_initialized': self._initialized
            }
    
    async def rebuild_index(self) -> Dict[str, Any]:
        """Rebuild the entire index"""
        try:
            # Get current stats
            current_stats = await self.document_store.get_collection_stats()
            
            # Reindex all documents
            result = await self.document_manager.reindex_all_documents()
            
            return {
                'previous_document_count': current_stats['total_documents'],
                'new_document_count': result['reindexed_documents'],
                'success': result['success']
            }
        except Exception as e:
            raise RAGError(f"Failed to rebuild index: {str(e)}")
    
    async def export_documents(self, category: Optional[str] = None) -> List[Dict[str, Any]]:
        """Export documents from the pipeline"""
        try:
            await self.initialize()
            
            if category:
                documents = await self.document_manager.get_documents_by_category(category, limit=1000)
            else:
                # Get all documents (sample)
                all_docs = await self.document_store.collection.get(limit=1000, include=["documents", "metadatas"])
                documents = []
                for i in range(len(all_docs['ids'])):
                    documents.append({
                        'id': all_docs['ids'][i],
                        'content': all_docs['documents'][i],
                        'metadata': all_docs['metadatas'][i]
                    })
            
            return documents
        except Exception as e:
            raise RAGError(f"Failed to export documents: {str(e)}")
