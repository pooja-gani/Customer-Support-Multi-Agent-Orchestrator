"""
Short-term memory implementation for Customer Support Squad
"""

import asyncio
import json
from typing import Any, Dict, List, Optional, Union
from datetime import datetime, timedelta
from collections import defaultdict
import threading
import time

from core.config import settings
from core.exceptions import MemoryError
from memory.interfaces import ShortTermMemoryInterface, MemoryBackend


class InMemoryBackend(MemoryBackend):
    """In-memory backend for short-term storage"""
    
    def __init__(self):
        self._storage: Dict[str, Dict[str, Any]] = {}
        self._locks: Dict[str, threading.Lock] = defaultdict(threading.Lock)
        self._cleanup_task: Optional[asyncio.Task] = None
        self._running = False
    
    async def get(self, key: str) -> Optional[Any]:
        """Get value by key"""
        with self._locks[key]:
            item = self._storage.get(key)
            if item is None:
                return None
            
            # Check if expired
            if item.get('ttl') and datetime.now() > item['expires_at']:
                del self._storage[key]
                return None
            
            return item['value']
    
    async def set(self, key: str, value: Any, ttl: Optional[int] = None) -> bool:
        """Set value with optional TTL"""
        try:
            with self._locks[key]:
                expires_at = None
                if ttl:
                    expires_at = datetime.now() + timedelta(seconds=ttl)
                
                self._storage[key] = {
                    'value': value,
                    'ttl': ttl,
                    'expires_at': expires_at,
                    'created_at': datetime.now(),
                    'accessed_at': datetime.now()
                }
            return True
        except Exception as e:
            raise MemoryError(f"Failed to set key {key}: {str(e)}")
    
    async def delete(self, key: str) -> bool:
        """Delete value by key"""
        try:
            with self._locks[key]:
                if key in self._storage:
                    del self._storage[key]
                    return True
                return False
        except Exception as e:
            raise MemoryError(f"Failed to delete key {key}: {str(e)}")
    
    async def exists(self, key: str) -> bool:
        """Check if key exists"""
        item = await self.get(key)
        return item is not None
    
    async def keys(self, pattern: str = "*") -> List[str]:
        """Get keys matching pattern"""
        try:
            import fnmatch
            all_keys = list(self._storage.keys())
            if pattern == "*":
                return all_keys
            return fnmatch.filter(all_keys, pattern)
        except Exception as e:
            raise MemoryError(f"Failed to get keys with pattern {pattern}: {str(e)}")
    
    async def clear(self) -> bool:
        """Clear all data"""
        try:
            with threading.Lock():
                self._storage.clear()
            return True
        except Exception as e:
            raise MemoryError(f"Failed to clear storage: {str(e)}")
    
    async def cleanup_expired(self) -> int:
        """Clean up expired entries"""
        try:
            current_time = datetime.now()
            expired_keys = []
            
            for key, item in self._storage.items():
                if item.get('expires_at') and current_time > item['expires_at']:
                    expired_keys.append(key)
            
            for key in expired_keys:
                await self.delete(key)
            
            return len(expired_keys)
        except Exception as e:
            raise MemoryError(f"Failed to cleanup expired entries: {str(e)}")
    
    async def get_stats(self) -> Dict[str, Any]:
        """Get storage statistics"""
        try:
            total_items = len(self._storage)
            expired_items = 0
            current_time = datetime.now()
            
            for item in self._storage.values():
                if item.get('expires_at') and current_time > item['expires_at']:
                    expired_items += 1
            
            return {
                'total_items': total_items,
                'expired_items': expired_items,
                'active_items': total_items - expired_items
            }
        except Exception as e:
            raise MemoryError(f"Failed to get stats: {str(e)}")


class ShortTermMemory(ShortTermMemoryInterface):
    """Short-term memory implementation for conversation context and temporary data"""
    
    def __init__(self, backend: Optional[MemoryBackend] = None):
        self.backend = backend or InMemoryBackend()
        self._cleanup_interval = 300  # 5 minutes
        self._cleanup_task: Optional[asyncio.Task] = None
        self._running = False
    
    async def start(self) -> None:
        """Start the memory system"""
        if not self._running:
            self._running = True
            self._cleanup_task = asyncio.create_task(self._cleanup_loop())
    
    async def stop(self) -> None:
        """Stop the memory system"""
        if self._running:
            self._running = False
            if self._cleanup_task:
                self._cleanup_task.cancel()
                try:
                    await self._cleanup_task
                except asyncio.CancelledError:
                    pass
    
    async def _cleanup_loop(self) -> None:
        """Background cleanup loop"""
        while self._running:
            try:
                await asyncio.sleep(self._cleanup_interval)
                await self.backend.cleanup_expired()
            except asyncio.CancelledError:
                break
            except Exception as e:
                # Log error but continue running
                print(f"Cleanup error: {e}")
    
    async def store_conversation_context(self, conversation_id: str, context: Dict[str, Any]) -> bool:
        """Store conversation context"""
        try:
            key = f"conversation:{conversation_id}"
            # Store with 24 hour TTL
            return await self.backend.set(key, context, ttl=86400)
        except Exception as e:
            raise MemoryError(f"Failed to store conversation context for {conversation_id}: {str(e)}")
    
    async def get_conversation_context(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        """Get conversation context"""
        try:
            key = f"conversation:{conversation_id}"
            return await self.backend.get(key)
        except Exception as e:
            raise MemoryError(f"Failed to get conversation context for {conversation_id}: {str(e)}")
    
    async def store_agent_state(self, agent_id: str, state: Dict[str, Any]) -> bool:
        """Store agent state"""
        try:
            key = f"agent:{agent_id}"
            # Store with 1 hour TTL
            return await self.backend.set(key, state, ttl=3600)
        except Exception as e:
            raise MemoryError(f"Failed to store agent state for {agent_id}: {str(e)}")
    
    async def get_agent_state(self, agent_id: str) -> Optional[Dict[str, Any]]:
        """Get agent state"""
        try:
            key = f"agent:{agent_id}"
            return await self.backend.get(key)
        except Exception as e:
            raise MemoryError(f"Failed to get agent state for {agent_id}: {str(e)}")
    
    async def store_temporary_data(self, key: str, data: Any, ttl: int = 3600) -> bool:
        """Store temporary data with TTL"""
        try:
            storage_key = f"temp:{key}"
            return await self.backend.set(storage_key, data, ttl=ttl)
        except Exception as e:
            raise MemoryError(f"Failed to store temporary data for {key}: {str(e)}")
    
    async def get_temporary_data(self, key: str) -> Optional[Any]:
        """Get temporary data"""
        try:
            storage_key = f"temp:{key}"
            return await self.backend.get(storage_key)
        except Exception as e:
            raise MemoryError(f"Failed to get temporary data for {key}: {str(e)}")
    
    async def store_routing_cache(self, query_hash: str, routing_result: Dict[str, Any], ttl: int = 1800) -> bool:
        """Cache routing results for 30 minutes"""
        try:
            key = f"routing:{query_hash}"
            return await self.backend.set(key, routing_result, ttl=ttl)
        except Exception as e:
            raise MemoryError(f"Failed to store routing cache for {query_hash}: {str(e)}")
    
    async def get_routing_cache(self, query_hash: str) -> Optional[Dict[str, Any]]:
        """Get cached routing result"""
        try:
            key = f"routing:{query_hash}"
            return await self.backend.get(key)
        except Exception as e:
            raise MemoryError(f"Failed to get routing cache for {query_hash}: {str(e)}")
    
    async def store_tool_result(self, tool_call_id: str, result: Dict[str, Any], ttl: int = 3600) -> bool:
        """Store tool execution result"""
        try:
            key = f"tool_result:{tool_call_id}"
            return await self.backend.set(key, result, ttl=ttl)
        except Exception as e:
            raise MemoryError(f"Failed to store tool result for {tool_call_id}: {str(e)}")
    
    async def get_tool_result(self, tool_call_id: str) -> Optional[Dict[str, Any]]:
        """Get tool execution result"""
        try:
            key = f"tool_result:{tool_call_id}"
            return await self.backend.get(key)
        except Exception as e:
            raise MemoryError(f"Failed to get tool result for {tool_call_id}: {str(e)}")
    
    async def store_session_data(self, session_id: str, data: Dict[str, Any], ttl: int = 7200) -> bool:
        """Store session data"""
        try:
            key = f"session:{session_id}"
            return await self.backend.set(key, data, ttl=ttl)
        except Exception as e:
            raise MemoryError(f"Failed to store session data for {session_id}: {str(e)}")
    
    async def get_session_data(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Get session data"""
        try:
            key = f"session:{session_id}"
            return await self.backend.get(key)
        except Exception as e:
            raise MemoryError(f"Failed to get session data for {session_id}: {str(e)}")
    
    async def store_rate_limit_data(self, user_id: str, limit_data: Dict[str, Any], ttl: int = 60) -> bool:
        """Store rate limiting data"""
        try:
            key = f"rate_limit:{user_id}"
            return await self.backend.set(key, limit_data, ttl=ttl)
        except Exception as e:
            raise MemoryError(f"Failed to store rate limit data for {user_id}: {str(e)}")
    
    async def get_rate_limit_data(self, user_id: str) -> Optional[Dict[str, Any]]:
        """Get rate limiting data"""
        try:
            key = f"rate_limit:{user_id}"
            return await self.backend.get(key)
        except Exception as e:
            raise MemoryError(f"Failed to get rate limit data for {user_id}: {str(e)}")
    
    async def get_memory_stats(self) -> Dict[str, Any]:
        """Get memory statistics"""
        try:
            if hasattr(self.backend, 'get_stats'):
                return await self.backend.get_stats()
            else:
                # Fallback basic stats
                keys = await self.backend.keys()
                return {
                    'total_keys': len(keys),
                    'backend_type': type(self.backend).__name__
                }
        except Exception as e:
            raise MemoryError(f"Failed to get memory stats: {str(e)}")
    
    async def clear_expired_data(self) -> int:
        """Manually trigger cleanup of expired data"""
        try:
            return await self.backend.cleanup_expired()
        except Exception as e:
            raise MemoryError(f"Failed to clear expired data: {str(e)}")
    
    async def export_data(self, pattern: str = "*") -> Dict[str, Any]:
        """Export data matching pattern (for debugging/backup)"""
        try:
            keys = await self.backend.keys(pattern)
            exported_data = {}
            
            for key in keys:
                value = await self.backend.get(key)
                if value is not None:
                    exported_data[key] = value
            
            return exported_data
        except Exception as e:
            raise MemoryError(f"Failed to export data with pattern {pattern}: {str(e)}")
    
    async def health_check(self) -> Dict[str, Any]:
        """Health check for memory system"""
        try:
            # Test basic operations
            test_key = "health_check_test"
            test_value = {"timestamp": datetime.now().isoformat()}
            
            # Test set
            set_success = await self.backend.set(test_key, test_value, ttl=10)
            
            # Test get
            retrieved_value = await self.backend.get(test_key)
            get_success = retrieved_value == test_value
            
            # Test delete
            delete_success = await self.backend.delete(test_key)
            
            # Get stats
            stats = await self.get_memory_stats()
            
            return {
                'status': 'healthy' if all([set_success, get_success, delete_success]) else 'unhealthy',
                'operations_test': {
                    'set': set_success,
                    'get': get_success,
                    'delete': delete_success
                },
                'stats': stats,
                'backend_type': type(self.backend).__name__,
                'running': self._running
            }
        except Exception as e:
            return {
                'status': 'error',
                'error': str(e),
                'backend_type': type(self.backend).__name__,
                'running': self._running
            }
