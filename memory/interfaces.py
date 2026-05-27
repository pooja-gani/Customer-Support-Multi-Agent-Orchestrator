"""
Memory interfaces and abstract classes
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Union
from datetime import datetime, timedelta


class MemoryBackend(ABC):
    """Abstract base class for memory backends"""
    
    @abstractmethod
    async def get(self, key: str) -> Optional[Any]:
        """Get value by key"""
        pass
    
    @abstractmethod
    async def set(self, key: str, value: Any, ttl: Optional[int] = None) -> bool:
        """Set value with optional TTL"""
        pass
    
    @abstractmethod
    async def delete(self, key: str) -> bool:
        """Delete value by key"""
        pass
    
    @abstractmethod
    async def exists(self, key: str) -> bool:
        """Check if key exists"""
        pass
    
    @abstractmethod
    async def keys(self, pattern: str = "*") -> List[str]:
        """Get keys matching pattern"""
        pass
    
    @abstractmethod
    async def clear(self) -> bool:
        """Clear all data"""
        pass
    
    @abstractmethod
    async def cleanup_expired(self) -> int:
        """Clean up expired entries, return count of cleaned items"""
        pass


class ShortTermMemoryInterface(ABC):
    """Interface for short-term memory operations"""
    
    @abstractmethod
    async def store_conversation_context(self, conversation_id: str, context: Dict[str, Any]) -> bool:
        """Store conversation context"""
        pass
    
    @abstractmethod
    async def get_conversation_context(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        """Get conversation context"""
        pass
    
    @abstractmethod
    async def store_agent_state(self, agent_id: str, state: Dict[str, Any]) -> bool:
        """Store agent state"""
        pass
    
    @abstractmethod
    async def get_agent_state(self, agent_id: str) -> Optional[Dict[str, Any]]:
        """Get agent state"""
        pass
    
    @abstractmethod
    async def store_temporary_data(self, key: str, data: Any, ttl: int = 3600) -> bool:
        """Store temporary data with TTL"""
        pass
    
    @abstractmethod
    async def get_temporary_data(self, key: str) -> Optional[Any]:
        """Get temporary data"""
        pass


class LongTermMemoryInterface(ABC):
    """Interface for long-term memory operations"""
    
    @abstractmethod
    async def store_user_preferences(self, user_id: str, preferences: Dict[str, Any]) -> bool:
        """Store user preferences"""
        pass
    
    @abstractmethod
    async def get_user_preferences(self, user_id: str) -> Optional[Dict[str, Any]]:
        """Get user preferences"""
        pass
    
    @abstractmethod
    async def store_conversation_summary(self, user_id: str, summary: Dict[str, Any]) -> bool:
        """Store conversation summary"""
        pass
    
    @abstractmethod
    async def get_conversation_summaries(self, user_id: str, limit: int = 10) -> List[Dict[str, Any]]:
        """Get conversation summaries"""
        pass
    
    @abstractmethod
    async def store_support_history(self, user_id: str, history: Dict[str, Any]) -> bool:
        """Store support history"""
        pass
    
    @abstractmethod
    async def get_support_history(self, user_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        """Get support history"""
        pass
    
    @abstractmethod
    async def search_memory(self, user_id: str, query: str, limit: int = 10) -> List[Dict[str, Any]]:
        """Search through user memory"""
        pass
    
    @abstractmethod
    async def update_user_profile(self, user_id: str, profile_data: Dict[str, Any]) -> bool:
        """Update user profile"""
        pass
    
    @abstractmethod
    async def get_user_profile(self, user_id: str) -> Optional[Dict[str, Any]]:
        """Get user profile"""
        pass
