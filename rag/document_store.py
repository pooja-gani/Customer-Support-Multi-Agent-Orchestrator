"""
Document store using ChromaDB for RAG pipeline
"""

import asyncio
import uuid
from typing import List, Dict, Any, Optional, Union
import chromadb
from chromadb.config import Settings as ChromaSettings
from chromadb.utils import embedding_functions

from core.config import settings
from core.exceptions import RAGError
from rag.embeddings import EmbeddingManager, ChromaEmbeddingFunction


class DocumentStore:
    """Document store using ChromaDB"""
    
    def __init__(self, 
                 collection_name: str = "tech_support_docs",
                 persist_directory: Optional[str] = None):
        self.collection_name = collection_name
        self.persist_directory = persist_directory or "./chroma_db"
        self.client: Optional[chromadb.Client] = None
        self.collection: Optional[chromadb.Collection] = None
        self.embedding_manager = EmbeddingManager()
        self._initialized = False
    
    async def initialize(self) -> None:
        """Initialize ChromaDB client and collection"""
        try:
            if not self._initialized:
                # Initialize ChromaDB client
                self.client = chromadb.PersistentClient(path=self.persist_directory)
                
                # Initialize embedding manager
                await self.embedding_manager.initialize()
                
                # Create or get collection
                embedding_function = ChromaEmbeddingFunction(self.embedding_manager)
                
                self.collection = self.client.get_or_create_collection(
                    name=self.collection_name,
                    embedding_function=embedding_function,
                    metadata={"description": "Tech support documentation"}
                )
                
                self._initialized = True
        except Exception as e:
            raise RAGError(f"Failed to initialize document store: {str(e)}")
    
    async def add_documents(self, 
                           documents: List[str],
                           metadatas: Optional[List[Dict[str, Any]]] = None,
                           ids: Optional[List[str]] = None) -> List[str]:
        """Add documents to the store"""
        try:
            await self.initialize()
            
            # Generate IDs if not provided
            if ids is None:
                ids = [str(uuid.uuid4()) for _ in documents]
            
            # Generate metadatas if not provided
            if metadatas is None:
                metadatas = [{"source": "unknown", "type": "document"} for _ in documents]
            
            # Add documents in batches
            batch_size = 100
            added_ids = []
            
            for i in range(0, len(documents), batch_size):
                batch_docs = documents[i:i + batch_size]
                batch_metas = metadatas[i:i + batch_size]
                batch_ids = ids[i:i + batch_size]
                
                # Add to ChromaDB
                self.collection.add(
                    documents=batch_docs,
                    metadatas=batch_metas,
                    ids=batch_ids
                )
                
                added_ids.extend(batch_ids)
            
            return added_ids
        except Exception as e:
            raise RAGError(f"Failed to add documents: {str(e)}")
    
    async def query_documents(self, 
                             query: str,
                             n_results: int = 5,
                             where: Optional[Dict[str, Any]] = None,
                             where_document: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Query documents from the store"""
        try:
            await self.initialize()
            
            # Query ChromaDB
            results = self.collection.query(
                query_texts=[query],
                n_results=n_results,
                where=where,
                where_document=where_document,
                include=["documents", "metadatas", "distances"]
            )
            
            # Format results
            formatted_results = []
            for i in range(len(results['ids'][0])):
                formatted_results.append({
                    'id': results['ids'][0][i],
                    'document': results['documents'][0][i],
                    'metadata': results['metadatas'][0][i],
                    'distance': results['distances'][0][i],
                    'similarity': 1 - results['distances'][0][i]  # Convert distance to similarity
                })
            
            return {
                'query': query,
                'results': formatted_results,
                'total_found': len(formatted_results)
            }
        except Exception as e:
            raise RAGError(f"Failed to query documents: {str(e)}")
    
    async def get_document_by_id(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """Get a specific document by ID"""
        try:
            await self.initialize()
            
            results = self.collection.get(
                ids=[doc_id],
                include=["documents", "metadatas"]
            )
            
            if results['ids']:
                return {
                    'id': results['ids'][0],
                    'document': results['documents'][0],
                    'metadata': results['metadatas'][0]
                }
            
            return None
        except Exception as e:
            raise RAGError(f"Failed to get document by ID {doc_id}: {str(e)}")
    
    async def update_document(self, 
                            doc_id: str,
                            document: Optional[str] = None,
                            metadata: Optional[Dict[str, Any]] = None) -> bool:
        """Update a document"""
        try:
            await self.initialize()
            
            update_data = {}
            if document is not None:
                update_data['documents'] = [document]
            if metadata is not None:
                update_data['metadatas'] = [metadata]
            
            if update_data:
                update_data['ids'] = [doc_id]
                self.collection.update(**update_data)
                return True
            
            return False
        except Exception as e:
            raise RAGError(f"Failed to update document {doc_id}: {str(e)}")
    
    async def delete_documents(self, ids: Optional[List[str]] = None,
                              where: Optional[Dict[str, Any]] = None) -> int:
        """Delete documents"""
        try:
            await self.initialize()
            
            delete_count = 0
            
            if ids:
                self.collection.delete(ids=ids)
                delete_count = len(ids)
            elif where:
                # Get documents that match the where clause first
                results = self.collection.get(where=where, include=["metadatas"])
                if results['ids']:
                    self.collection.delete(ids=results['ids'])
                    delete_count = len(results['ids'])
            
            return delete_count
        except Exception as e:
            raise RAGError(f"Failed to delete documents: {str(e)}")
    
    async def get_collection_stats(self) -> Dict[str, Any]:
        """Get collection statistics"""
        try:
            await self.initialize()
            
            count = self.collection.count()
            
            # Get sample of documents to analyze
            sample_results = self.collection.get(limit=100, include=["metadatas"])
            
            # Analyze metadata
            categories = {}
            sources = {}
            
            for metadata in sample_results['metadatas']:
                category = metadata.get('category', 'unknown')
                source = metadata.get('source', 'unknown')
                
                categories[category] = categories.get(category, 0) + 1
                sources[source] = sources.get(source, 0) + 1
            
            return {
                'collection_name': self.collection_name,
                'total_documents': count,
                'sample_categories': categories,
                'sample_sources': sources,
                'embedding_dimension': self.embedding_manager.get_embedding_dimension(),
                'persist_directory': self.persist_directory
            }
        except Exception as e:
            raise RAGError(f"Failed to get collection stats: {str(e)}")
    
    async def search_by_metadata(self, 
                                where: Dict[str, Any],
                                limit: int = 10) -> List[Dict[str, Any]]:
        """Search documents by metadata"""
        try:
            await self.initialize()
            
            results = self.collection.get(
                where=where,
                limit=limit,
                include=["documents", "metadatas"]
            )
            
            formatted_results = []
            for i in range(len(results['ids'])):
                formatted_results.append({
                    'id': results['ids'][i],
                    'document': results['documents'][i],
                    'metadata': results['metadatas'][i]
                })
            
            return formatted_results
        except Exception as e:
            raise RAGError(f"Failed to search by metadata: {str(e)}")
    
    async def clear_collection(self) -> bool:
        """Clear all documents from the collection"""
        try:
            await self.initialize()
            
            # Delete the collection and recreate it
            self.client.delete_collection(name=self.collection_name)
            
            embedding_function = ChromaEmbeddingFunction(self.embedding_manager)
            self.collection = self.client.create_collection(
                name=self.collection_name,
                embedding_function=embedding_function,
                metadata={"description": "Tech support documentation"}
            )
            
            return True
        except Exception as e:
            raise RAGError(f"Failed to clear collection: {str(e)}")
    
    async def backup_collection(self, backup_path: str) -> bool:
        """Backup the collection"""
        try:
            await self.initialize()
            
            # Get all documents
            all_docs = self.collection.get(include=["documents", "metadatas"])
            
            backup_data = {
                'collection_name': self.collection_name,
                'documents': all_docs['documents'],
                'metadatas': all_docs['metadatas'],
                'ids': all_docs['ids'],
                'backup_timestamp': str(asyncio.get_event_loop().time())
            }
            
            # Save to file (simplified - in production use proper backup)
            import json
            with open(backup_path, 'w') as f:
                json.dump(backup_data, f, indent=2, default=str)
            
            return True
        except Exception as e:
            raise RAGError(f"Failed to backup collection: {str(e)}")
    
    async def restore_collection(self, backup_path: str) -> bool:
        """Restore collection from backup"""
        try:
            await self.initialize()
            
            # Clear current collection
            await self.clear_collection()
            
            # Load backup data
            import json
            with open(backup_path, 'r') as f:
                backup_data = json.load(f)
            
            # Restore documents
            await self.add_documents(
                documents=backup_data['documents'],
                metadatas=backup_data['metadatas'],
                ids=backup_data['ids']
            )
            
            return True
        except Exception as e:
            raise RAGError(f"Failed to restore collection: {str(e)}")
    
    def health_check(self) -> Dict[str, Any]:
        """Health check for document store"""
        return {
            'initialized': self._initialized,
            'collection_name': self.collection_name,
            'persist_directory': self.persist_directory,
            'client_connected': self.client is not None,
            'collection_exists': self.collection is not None,
            'embedding_manager': self.embedding_manager.health_check()
        }
