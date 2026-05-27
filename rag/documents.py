"""
Document management for RAG pipeline
"""

import asyncio
from typing import List, Dict, Any, Optional, Union
from pathlib import Path
import json
import re
from datetime import datetime

from core.config import settings
from core.exceptions import RAGError
from rag.document_store import DocumentStore


class DocumentManager:
    """Manages document loading, processing, and indexing"""
    
    def __init__(self, document_store: DocumentStore):
        self.document_store = document_store
        self.chunk_size = settings.chunk_size
        self.chunk_overlap = settings.chunk_overlap
    
    async def load_and_index_documents(self, documents_path: str) -> Dict[str, Any]:
        """Load documents from path and index them"""
        try:
            documents_path = Path(documents_path)
            
            if not documents_path.exists():
                raise RAGError(f"Documents path does not exist: {documents_path}")
            
            # Load all documents
            all_documents = []
            
            if documents_path.is_file():
                # Single file
                docs = await self._load_document_file(documents_path)
                all_documents.extend(docs)
            elif documents_path.is_dir():
                # Directory of files
                for file_path in documents_path.rglob("*"):
                    if file_path.is_file() and file_path.suffix in ['.txt', '.md', '.json']:
                        docs = await self._load_document_file(file_path)
                        all_documents.extend(docs)
            
            # Process and chunk documents
            processed_docs = await self._process_documents(all_documents)
            
            # Index documents
            if processed_docs:
                documents = [doc['content'] for doc in processed_docs]
                metadatas = [doc['metadata'] for doc in processed_docs]
                
                added_ids = await self.document_store.add_documents(
                    documents=documents,
                    metadatas=metadatas
                )
                
                return {
                    'loaded_files': len(all_documents),
                    'processed_chunks': len(processed_docs),
                    'indexed_documents': len(added_ids),
                    'document_ids': added_ids
                }
            else:
                return {
                    'loaded_files': len(all_documents),
                    'processed_chunks': 0,
                    'indexed_documents': 0,
                    'document_ids': []
                }
        except Exception as e:
            raise RAGError(f"Failed to load and index documents: {str(e)}")
    
    async def _load_document_file(self, file_path: Path) -> List[Dict[str, Any]]:
        """Load documents from a single file"""
        try:
            documents = []
            
            if file_path.suffix == '.json':
                documents = await self._load_json_file(file_path)
            elif file_path.suffix in ['.txt', '.md']:
                documents = await self._load_text_file(file_path)
            
            return documents
        except Exception as e:
            raise RAGError(f"Failed to load document file {file_path}: {str(e)}")
    
    async def _load_json_file(self, file_path: Path) -> List[Dict[str, Any]]:
        """Load documents from JSON file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            documents = []
            
            if isinstance(data, list):
                # Array of documents
                for i, doc in enumerate(data):
                    if isinstance(doc, dict) and 'content' in doc:
                        documents.append({
                            'content': doc['content'],
                            'metadata': {
                                'source': str(file_path),
                                'file_type': 'json',
                                'document_index': i,
                                **doc.get('metadata', {})
                            }
                        })
            elif isinstance(data, dict):
                # Single document or structured data
                if 'content' in data:
                    documents.append({
                        'content': data['content'],
                        'metadata': {
                            'source': str(file_path),
                            'file_type': 'json',
                            **data.get('metadata', {})
                        }
                    })
                else:
                    # Convert dict to string content
                    content = json.dumps(data, indent=2)
                    documents.append({
                        'content': content,
                        'metadata': {
                            'source': str(file_path),
                            'file_type': 'json',
                            'structured_data': True
                        }
                    })
            
            return documents
        except Exception as e:
            raise RAGError(f"Failed to load JSON file {file_path}: {str(e)}")
    
    async def _load_text_file(self, file_path: Path) -> List[Dict[str, Any]]:
        """Load documents from text or markdown file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Split into sections if markdown
            if file_path.suffix == '.md':
                sections = self._split_markdown_sections(content)
            else:
                sections = [{'title': 'Document', 'content': content}]
            
            documents = []
            for i, section in enumerate(sections):
                documents.append({
                    'content': section['content'],
                    'metadata': {
                        'source': str(file_path),
                        'file_type': file_path.suffix[1:],  # Remove the dot
                        'section_title': section['title'],
                        'section_index': i
                    }
                })
            
            return documents
        except Exception as e:
            raise RAGError(f"Failed to load text file {file_path}: {str(e)}")
    
    def _split_markdown_sections(self, content: str) -> List[Dict[str, Any]]:
        """Split markdown content into sections"""
        try:
            sections = []
            
            # Split by headers
            header_pattern = r'^(#{1,6})\s+(.+)$'
            lines = content.split('\n')
            
            current_section = {'title': 'Introduction', 'content': ''}
            
            for line in lines:
                header_match = re.match(header_pattern, line)
                if header_match:
                    # Save previous section
                    if current_section['content'].strip():
                        sections.append(current_section)
                    
                    # Start new section
                    current_section = {
                        'title': header_match.group(2),
                        'content': line + '\n'
                    }
                else:
                    current_section['content'] += line + '\n'
            
            # Add last section
            if current_section['content'].strip():
                sections.append(current_section)
            
            return sections
        except Exception:
            # Fallback to single section
            return [{'title': 'Document', 'content': content}]
    
    async def _process_documents(self, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Process and chunk documents"""
        try:
            processed_docs = []
            
            for doc in documents:
                content = doc['content']
                metadata = doc['metadata']
                
                # Chunk the content
                chunks = self._chunk_text(content)
                
                for i, chunk in enumerate(chunks):
                    chunk_metadata = metadata.copy()
                    chunk_metadata.update({
                        'chunk_index': i,
                        'total_chunks': len(chunks),
                        'chunk_size': len(chunk)
                    })
                    
                    # Add category based on content or metadata
                    category = self._categorize_content(chunk, metadata)
                    chunk_metadata['category'] = category
                    
                    processed_docs.append({
                        'content': chunk,
                        'metadata': chunk_metadata
                    })
            
            return processed_docs
        except Exception as e:
            raise RAGError(f"Failed to process documents: {str(e)}")
    
    def _chunk_text(self, text: str) -> List[str]:
        """Chunk text into smaller pieces"""
        try:
            if len(text) <= self.chunk_size:
                return [text]
            
            chunks = []
            start = 0
            
            while start < len(text):
                end = start + self.chunk_size
                
                if end >= len(text):
                    # Last chunk
                    chunks.append(text[start:])
                    break
                
                # Try to break at sentence or paragraph boundary
                chunk_text = text[start:end]
                
                # Look for sentence endings
                sentence_endings = ['. ', '! ', '? ', '\n']
                best_break = -1
                
                for ending in sentence_endings:
                    last_occurrence = chunk_text.rfind(ending)
                    if last_occurrence > best_break:
                        best_break = last_occurrence
                
                if best_break > 0:
                    end = start + best_break + 1
                
                chunks.append(text[start:end])
                
                # Start next chunk with overlap
                start = max(0, end - self.chunk_overlap)
            
            return chunks
        except Exception:
            # Fallback: simple chunking
            chunks = []
            for i in range(0, len(text), self.chunk_size):
                chunks.append(text[i:i + self.chunk_size])
            return chunks
    
    def _categorize_content(self, content: str, metadata: Dict[str, Any]) -> str:
        """Categorize document content"""
        try:
            content_lower = content.lower()
            
            # Check for explicit category in metadata
            if 'category' in metadata:
                return metadata['category']
            
            # Check section title for clues
            section_title = metadata.get('section_title', '').lower()
            
            # Installation related
            if any(keyword in content_lower or keyword in section_title for keyword in 
                   ['install', 'setup', 'installation', 'getting started']):
                return 'installation'
            
            # Troubleshooting
            if any(keyword in content_lower or keyword in section_title for keyword in 
                   ['troubleshoot', 'error', 'problem', 'issue', 'fix', 'debug']):
                return 'troubleshooting'
            
            # Configuration
            if any(keyword in content_lower or keyword in section_title for keyword in 
                   ['config', 'setting', 'configure', 'option']):
                return 'configuration'
            
            # FAQ
            if any(keyword in content_lower or keyword in section_title for keyword in 
                   ['faq', 'frequently asked', 'question', 'answer']):
                return 'faq'
            
            # Documentation
            if any(keyword in content_lower or keyword in section_title for keyword in 
                   ['documentation', 'guide', 'tutorial', 'how to']):
                return 'documentation'
            
            # Default
            return 'general'
        except Exception:
            return 'general'
    
    async def add_sample_documents(self) -> Dict[str, Any]:
        """Add sample tech support documents"""
        try:
            sample_docs = self._get_sample_documents()
            
            # Process and chunk documents
            processed_docs = await self._process_documents(sample_docs)
            
            # Index documents
            if processed_docs:
                documents = [doc['content'] for doc in processed_docs]
                metadatas = [doc['metadata'] for doc in processed_docs]
                
                added_ids = await self.document_store.add_documents(
                    documents=documents,
                    metadatas=metadatas
                )
                
                return {
                    'sample_documents_loaded': len(sample_docs),
                    'processed_chunks': len(processed_docs),
                    'indexed_documents': len(added_ids),
                    'document_ids': added_ids
                }
            else:
                return {
                    'sample_documents_loaded': 0,
                    'processed_chunks': 0,
                    'indexed_documents': 0,
                    'document_ids': []
                }
        except Exception as e:
            raise RAGError(f"Failed to add sample documents: {str(e)}")
    
    def _get_sample_documents(self) -> List[Dict[str, Any]]:
        """Get sample tech support documents"""
        return [
            {
                'content': '''# Installation Guide

## System Requirements
- Python 3.8 or higher
- 4GB RAM minimum
- 10GB free disk space

## Installation Steps

1. Download the installer from our website
2. Run the installer with administrator privileges
3. Follow the installation wizard
4. Restart your computer after installation

## Common Installation Issues

### Issue: "Access Denied" Error
**Solution**: Run the installer as administrator. Right-click the installer and select "Run as administrator".

### Issue: Insufficient Disk Space
**Solution**: Free up at least 10GB of disk space and try again.

### Issue: Python Version Incompatible
**Solution**: Upgrade to Python 3.8 or higher. You can download Python from python.org.

## Verification
After installation, verify by running:
```bash
product --version
```

You should see the version number displayed.''',
                'metadata': {
                    'source': 'sample_docs',
                    'file_type': 'md',
                    'section_title': 'Installation Guide',
                    'category': 'installation'
                }
            },
            {
                'content': '''# Troubleshooting Guide

## Common Problems and Solutions

### Product Won't Start

**Symptoms**: Double-clicking the icon does nothing, or you see an error message.

**Solutions**:
1. Check if the product is already running in the background
2. Restart your computer
3. Reinstall the product
4. Check system requirements

### Connection Issues

**Symptoms**: Cannot connect to servers, timeout errors.

**Solutions**:
1. Check your internet connection
2. Verify firewall settings
3. Try connecting from a different network
4. Contact your network administrator

### Performance Issues

**Symptoms**: Slow response times, lag, freezing.

**Solutions**:
1. Close unnecessary applications
2. Clear cache and temporary files
3. Update to the latest version
4. Check system resources

## Error Codes

### Error 1001: Authentication Failed
- Check your username and password
- Verify your account is active
- Contact support if issues persist

### Error 2002: Database Connection Failed
- Check database server status
- Verify connection settings
- Restart database service

### Error 3003: License Expired
- Check license expiration date
- Renew your license
- Contact sales team

## Getting Additional Help

If you continue to experience issues:
1. Check our knowledge base at support.example.com
2. Contact our support team at support@example.com
3. Join our community forum at forum.example.com''',
                'metadata': {
                    'source': 'sample_docs',
                    'file_type': 'md',
                    'section_title': 'Troubleshooting Guide',
                    'category': 'troubleshooting'
                }
            },
            {
                'content': '''# Frequently Asked Questions (FAQ)

## General Questions

**Q: What is the product warranty period?**
A: Our products come with a 1-year standard warranty. Extended warranty options are available.

**Q: Can I use the product on multiple computers?**
A: Yes, with a multi-user license. Single-user licenses are limited to one computer.

**Q: How do I update to the latest version?**
A: Use the built-in update feature or download the latest version from our website.

## Technical Questions

**Q: What programming languages are supported?**
A: We support Python, JavaScript, Java, C#, and C++.

**Q: Is there a mobile app available?**
A: Yes, mobile apps are available for iOS and Android.

**Q: Can I integrate with third-party tools?**
A: Yes, we provide APIs and SDKs for integration.

## Account and Billing

**Q: How do I reset my password?**
A: Click "Forgot Password" on the login page or contact support.

**Q: What payment methods do you accept?**
A: We accept credit cards, PayPal, and bank transfers.

**Q: Can I cancel my subscription anytime?**
A: Yes, you can cancel your subscription with no cancellation fees.

## Support

**Q: What are your support hours?**
A: We offer 24/7 support for enterprise customers and 9-5 support for standard customers.

**Q: How quickly can I expect a response?**
A: Response times vary by plan:
- Enterprise: Within 1 hour
- Professional: Within 4 hours
- Basic: Within 24 hours

**Q: Do you offer training?**
A: Yes, we offer online training sessions and on-site training for enterprise customers.''',
                'metadata': {
                    'source': 'sample_docs',
                    'file_type': 'md',
                    'section_title': 'FAQ',
                    'category': 'faq'
                }
            },
            {
                'content': '''# Configuration Guide

## Basic Configuration

### Database Settings
Configure your database connection in the config file:

```json
{
  "database": {
    "host": "localhost",
    "port": 5432,
    "name": "myapp",
    "username": "admin",
    "password": "your_password"
  }
}
```

### Server Settings
Adjust server performance settings:

```json
{
  "server": {
    "port": 8080,
    "workers": 4,
    "timeout": 30,
    "max_connections": 1000
  }
}
```

## Advanced Configuration

### Security Settings
Enable security features:

```json
{
  "security": {
    "enable_ssl": true,
    "require_auth": true,
    "session_timeout": 3600,
    "max_login_attempts": 5
  }
}
```

### Logging Configuration
Set up logging levels and outputs:

```json
{
  "logging": {
    "level": "INFO",
    "file": "/var/log/app.log",
    "max_size": "100MB",
    "backup_count": 5
  }
}
```

## Environment-Specific Configs

### Development
```json
{
  "environment": "development",
  "debug": true,
  "hot_reload": true
}
```

### Production
```json
{
  "environment": "production",
  "debug": false,
  "cache_enabled": true,
  "compression": true
}
```

## Configuration Validation

After making changes, validate your configuration:

```bash
app config validate
```

Common validation errors:
- Invalid JSON syntax
- Missing required fields
- Invalid port numbers
- Incorrect file paths

## Best Practices

1. Use environment variables for sensitive data
2. Keep configuration files under version control
3. Document custom configuration changes
4. Test configuration changes in staging first
5. Backup configuration before major changes''',
                'metadata': {
                    'source': 'sample_docs',
                    'file_type': 'md',
                    'section_title': 'Configuration Guide',
                    'category': 'configuration'
                }
            },
            {
                'content': '''# API Documentation

## Authentication

All API requests require authentication using an API key:

```http
Authorization: Bearer YOUR_API_KEY
```

## Base URL
```
https://api.example.com/v1
```

## Endpoints

### Users

#### Get User Profile
```http
GET /users/{user_id}
```

**Response**:
```json
{
  "id": "user123",
  "name": "John Doe",
  "email": "john@example.com",
  "created_at": "2023-01-01T00:00:00Z"
}
```

#### Update User
```http
PUT /users/{user_id}
```

**Request Body**:
```json
{
  "name": "Jane Doe",
  "email": "jane@example.com"
}
```

### Products

#### List Products
```http
GET /products
```

**Query Parameters**:
- `page`: Page number (default: 1)
- `limit`: Items per page (default: 20)
- `category`: Filter by category

**Response**:
```json
{
  "products": [
    {
      "id": "prod123",
      "name": "Product Name",
      "price": 99.99,
      "category": "software"
    }
  ],
  "total": 100,
  "page": 1
}
```

#### Create Product
```http
POST /products
```

**Request Body**:
```json
{
  "name": "New Product",
  "price": 149.99,
  "category": "software",
  "description": "Product description"
}
```

## Error Handling

The API returns standard HTTP status codes:

- `200`: Success
- `201`: Created
- `400`: Bad Request
- `401`: Unauthorized
- `403`: Forbidden
- `404`: Not Found
- `500`: Internal Server Error

**Error Response Format**:
```json
{
  "error": {
    "code": "INVALID_INPUT",
    "message": "Invalid input data",
    "details": {
      "field": "email",
      "reason": "Invalid email format"
    }
  }
}
```

## Rate Limiting

API requests are rate-limited:
- Standard: 100 requests per hour
- Premium: 1000 requests per hour
- Enterprise: 10000 requests per hour

Rate limit headers are included in responses:
```http
X-RateLimit-Limit: 100
X-RateLimit-Remaining: 95
X-RateLimit-Reset: 1640995200
```

## SDKs and Libraries

We provide official SDKs for:
- Python
- JavaScript/Node.js
- Java
- C#
- PHP

Install the Python SDK:
```bash
pip install example-api
```

Basic usage:
```python
from example_api import Client

client = Client(api_key="YOUR_API_KEY")
user = client.users.get("user123")
```''',
                'metadata': {
                    'source': 'sample_docs',
                    'file_type': 'md',
                    'section_title': 'API Documentation',
                    'category': 'documentation'
                }
            }
        ]
    
    async def reindex_all_documents(self) -> Dict[str, Any]:
        """Reindex all documents (useful for configuration changes)"""
        try:
            # Get current stats
            current_stats = await self.document_store.get_collection_stats()
            
            # Clear and recreate collection
            await self.document_store.clear_collection()
            
            # Re-add sample documents
            result = await self.add_sample_documents()
            
            return {
                'previous_document_count': current_stats['total_documents'],
                'reindexed_documents': result['indexed_documents'],
                'success': True
            }
        except Exception as e:
            raise RAGError(f"Failed to reindex documents: {str(e)}")
    
    async def get_document_categories(self) -> List[str]:
        """Get all document categories"""
        try:
            # Sample by category
            categories = ['installation', 'troubleshooting', 'configuration', 'faq', 'documentation', 'general']
            
            # Check which categories actually exist in the collection
            existing_categories = []
            
            for category in categories:
                docs = await self.document_store.search_by_metadata(
                    where={"category": category},
                    limit=1
                )
                if docs:
                    existing_categories.append(category)
            
            return existing_categories
        except Exception as e:
            raise RAGError(f"Failed to get document categories: {str(e)}")
    
    async def get_documents_by_category(self, category: str, limit: int = 10) -> List[Dict[str, Any]]:
        """Get documents from a specific category"""
        try:
            return await self.document_store.search_by_metadata(
                where={"category": category},
                limit=limit
            )
        except Exception as e:
            raise RAGError(f"Failed to get documents by category {category}: {str(e)}")
