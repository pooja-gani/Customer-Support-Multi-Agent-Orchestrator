"""
Long-term memory implementation for Customer Support Squad
"""

import asyncio
import json
import hashlib
from typing import Any, Dict, List, Optional, Union
from datetime import datetime, timedelta
from collections import defaultdict
import threading
import re

from core.config import settings
from core.exceptions import MemoryError
from schemas.memory_schemas import (
    UserPreferences, ConversationSummary, RefundHistory, 
    SupportHistory, UserProfile, MemoryQuery, MemoryResult
)
from memory.interfaces import LongTermMemoryInterface, MemoryBackend


class InMemoryLongTermBackend(MemoryBackend):
    """In-memory backend for long-term storage"""
    
    def __init__(self):
        self._storage: Dict[str, Dict[str, Any]] = {}
        self._indexes: Dict[str, Dict[str, set]] = defaultdict(lambda: defaultdict(set))
        self._locks: Dict[str, threading.Lock] = defaultdict(threading.Lock)
    
    async def get(self, key: str) -> Optional[Any]:
        """Get value by key"""
        with self._locks[key]:
            item = self._storage.get(key)
            if item is None:
                return None
            
            # Check if expired
            if item.get('ttl') and datetime.now() > item['expires_at']:
                await self._remove_from_indexes(key, item)
                del self._storage[key]
                return None
            
            # Update access time
            item['accessed_at'] = datetime.now()
            return item['value']
    
    async def set(self, key: str, value: Any, ttl: Optional[int] = None) -> bool:
        """Set value with optional TTL"""
        try:
            with self._locks[key]:
                expires_at = None
                if ttl:
                    expires_at = datetime.now() + timedelta(seconds=ttl)
                
                # Remove old indexes if key exists
                if key in self._storage:
                    await self._remove_from_indexes(key, self._storage[key])
                
                # Store new value
                self._storage[key] = {
                    'value': value,
                    'ttl': ttl,
                    'expires_at': expires_at,
                    'created_at': datetime.now(),
                    'accessed_at': datetime.now()
                }
                
                # Add to indexes
                await self._add_to_indexes(key, value)
            
            return True
        except Exception as e:
            raise MemoryError(f"Failed to set key {key}: {str(e)}")
    
    async def delete(self, key: str) -> bool:
        """Delete value by key"""
        try:
            with self._locks[key]:
                if key in self._storage:
                    await self._remove_from_indexes(key, self._storage[key])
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
                self._indexes.clear()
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
    
    async def _add_to_indexes(self, key: str, value: Any) -> None:
        """Add key to indexes"""
        try:
            if isinstance(value, dict):
                # Index by user_id
                if 'user_id' in value:
                    self._indexes['user_id'][value['user_id']].add(key)
                
                # Index by type
                if 'type' in value:
                    self._indexes['type'][value['type']].add(key)
                
                # Index by category
                if 'category' in value:
                    self._indexes['category'][value['category']].add(key)
                
                # Index by date (for time-based queries)
                if 'created_at' in value:
                    date_key = value['created_at'].strftime('%Y-%m-%d')
                    self._indexes['date'][date_key].add(key)
        except Exception:
            # Indexing failures should not break storage
            pass
    
    async def _remove_from_indexes(self, key: str, value: Any) -> None:
        """Remove key from indexes"""
        try:
            if isinstance(value, dict):
                if 'user_id' in value:
                    self._indexes['user_id'][value['user_id']].discard(key)
                
                if 'type' in value:
                    self._indexes['type'][value['type']].discard(key)
                
                if 'category' in value:
                    self._indexes['category'][value['category']].discard(key)
                
                if 'created_at' in value:
                    date_key = value['created_at'].strftime('%Y-%m-%d')
                    self._indexes['date'][date_key].discard(key)
        except Exception:
            # Indexing failures should not break storage
            pass
    
    async def query_by_index(self, index_name: str, index_value: str) -> List[str]:
        """Query keys by index"""
        try:
            return list(self._indexes.get(index_name, {}).get(index_value, set()))
        except Exception as e:
            raise MemoryError(f"Failed to query index {index_name} with value {index_value}: {str(e)}")


class LongTermMemory(LongTermMemoryInterface):
    """Long-term memory implementation for user data and history"""
    
    def __init__(self, backend: Optional[MemoryBackend] = None):
        self.backend = backend or InMemoryLongTermBackend()
    
    async def store_user_preferences(self, user_id: str, preferences: Dict[str, Any]) -> bool:
        """Store user preferences"""
        try:
            key = f"preferences:{user_id}"
            
            # Add metadata
            preferences_data = {
                'type': 'preferences',
                'user_id': user_id,
                'data': preferences,
                'created_at': datetime.now(),
                'updated_at': datetime.now()
            }
            
            return await self.backend.set(key, preferences_data)
        except Exception as e:
            raise MemoryError(f"Failed to store user preferences for {user_id}: {str(e)}")
    
    async def get_user_preferences(self, user_id: str) -> Optional[Dict[str, Any]]:
        """Get user preferences"""
        try:
            key = f"preferences:{user_id}"
            result = await self.backend.get(key)
            return result.get('data') if result else None
        except Exception as e:
            raise MemoryError(f"Failed to get user preferences for {user_id}: {str(e)}")
    
    async def store_conversation_summary(self, user_id: str, summary: Dict[str, Any]) -> bool:
        """Store conversation summary"""
        try:
            # Generate unique summary ID
            summary_id = f"summary_{user_id}_{int(datetime.now().timestamp())}"
            key = f"summary:{summary_id}"
            
            # Add metadata
            summary_data = {
                'type': 'summary',
                'user_id': user_id,
                'summary_id': summary_id,
                'data': summary,
                'created_at': datetime.now()
            }
            
            return await self.backend.set(key, summary_data)
        except Exception as e:
            raise MemoryError(f"Failed to store conversation summary for {user_id}: {str(e)}")
    
    async def get_conversation_summaries(self, user_id: str, limit: int = 10) -> List[Dict[str, Any]]:
        """Get conversation summaries"""
        try:
            if hasattr(self.backend, 'query_by_index'):
                # Use index if available
                keys = await self.backend.query_by_index('user_id', user_id)
                summary_keys = [k for k in keys if k.startswith('summary:')]
            else:
                # Fallback to pattern matching
                pattern = f"summary:summary_{user_id}_*"
                summary_keys = await self.backend.keys(pattern)
            
            # Get summaries and sort by creation time
            summaries = []
            for key in summary_keys:
                result = await self.backend.get(key)
                if result:
                    summaries.append(result)
            
            # Sort by created_at descending
            summaries.sort(key=lambda x: x['created_at'], reverse=True)
            
            # Return limited results
            return [s['data'] for s in summaries[:limit]]
        except Exception as e:
            raise MemoryError(f"Failed to get conversation summaries for {user_id}: {str(e)}")
    
    async def store_support_history(self, user_id: str, history: Dict[str, Any]) -> bool:
        """Store support history"""
        try:
            # Generate unique history ID
            history_id = f"history_{user_id}_{int(datetime.now().timestamp())}"
            key = f"history:{history_id}"
            
            # Add metadata
            history_data = {
                'type': 'history',
                'user_id': user_id,
                'history_id': history_id,
                'data': history,
                'created_at': datetime.now()
            }
            
            return await self.backend.set(key, history_data)
        except Exception as e:
            raise MemoryError(f"Failed to store support history for {user_id}: {str(e)}")
    
    async def get_support_history(self, user_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        """Get support history"""
        try:
            if hasattr(self.backend, 'query_by_index'):
                # Use index if available
                keys = await self.backend.query_by_index('user_id', user_id)
                history_keys = [k for k in keys if k.startswith('history:')]
            else:
                # Fallback to pattern matching
                pattern = f"history:history_{user_id}_*"
                history_keys = await self.backend.keys(pattern)
            
            # Get history and sort by creation time
            history_items = []
            for key in history_keys:
                result = await self.backend.get(key)
                if result:
                    history_items.append(result)
            
            # Sort by created_at descending
            history_items.sort(key=lambda x: x['created_at'], reverse=True)
            
            # Return limited results
            return [h['data'] for h in history_items[:limit]]
        except Exception as e:
            raise MemoryError(f"Failed to get support history for {user_id}: {str(e)}")
    
    async def search_memory(self, user_id: str, query: str, limit: int = 10) -> List[Dict[str, Any]]:
        """Search through user memory"""
        try:
            # Get all user data
            all_keys = []
            if hasattr(self.backend, 'query_by_index'):
                all_keys = await self.backend.query_by_index('user_id', user_id)
            else:
                # Fallback to pattern matching
                patterns = [
                    f"preferences:{user_id}",
                    f"summary:summary_{user_id}_*",
                    f"history:history_{user_id}_*",
                    f"refund:refund_{user_id}_*",
                    f"profile:{user_id}"
                ]
                for pattern in patterns:
                    all_keys.extend(await self.backend.keys(pattern))
            
            # Search through all items
            results = []
            query_lower = query.lower()
            
            for key in all_keys:
                try:
                    item = await self.backend.get(key)
                    if item and 'data' in item:
                        # Simple text search in data
                        data_str = json.dumps(item['data']).lower()
                        if query_lower in data_str:
                            results.append({
                                'key': key,
                                'type': item.get('type', 'unknown'),
                                'data': item['data'],
                                'created_at': item.get('created_at'),
                                'relevance_score': self._calculate_relevance(query_lower, data_str)
                            })
                except Exception:
                    # Skip items that can't be processed
                    continue
            
            # Sort by relevance score and creation time
            results.sort(key=lambda x: (x.get('relevance_score', 0), x.get('created_at', datetime.min)), reverse=True)
            
            return results[:limit]
        except Exception as e:
            raise MemoryError(f"Failed to search memory for user {user_id}: {str(e)}")
    
    def _calculate_relevance(self, query: str, text: str) -> float:
        """Calculate simple relevance score"""
        try:
            # Simple relevance based on query frequency and position
            words = query.split()
            score = 0.0
            
            for word in words:
                if word in text:
                    # Exact match
                    score += 1.0
                    
                    # Bonus for word at start
                    if text.startswith(word):
                        score += 0.5
                    
                    # Bonus for multiple occurrences
                    count = text.count(word)
                    if count > 1:
                        score += (count - 1) * 0.2
            
            return score
        except Exception:
            return 0.0
    
    async def update_user_profile(self, user_id: str, profile_data: Dict[str, Any]) -> bool:
        """Update user profile"""
        try:
            key = f"profile:{user_id}"
            
            # Get existing profile
            existing = await self.backend.get(key)
            
            # Merge with existing data
            if existing and 'data' in existing:
                merged_data = {**existing['data'], **profile_data}
            else:
                merged_data = profile_data
            
            # Add metadata
            profile = {
                'type': 'profile',
                'user_id': user_id,
                'data': merged_data,
                'created_at': existing.get('created_at', datetime.now()) if existing else datetime.now(),
                'updated_at': datetime.now()
            }
            
            return await self.backend.set(key, profile)
        except Exception as e:
            raise MemoryError(f"Failed to update user profile for {user_id}: {str(e)}")
    
    async def get_user_profile(self, user_id: str) -> Optional[Dict[str, Any]]:
        """Get user profile"""
        try:
            key = f"profile:{user_id}"
            result = await self.backend.get(key)
            return result.get('data') if result else None
        except Exception as e:
            raise MemoryError(f"Failed to get user profile for {user_id}: {str(e)}")
    
    async def store_refund_history(self, user_id: str, refund_data: Dict[str, Any]) -> bool:
        """Store refund history"""
        try:
            # Generate unique refund ID
            refund_id = f"refund_{user_id}_{int(datetime.now().timestamp())}"
            key = f"refund:{refund_id}"
            
            # Add metadata
            refund_record = {
                'type': 'refund',
                'user_id': user_id,
                'refund_id': refund_id,
                'data': refund_data,
                'created_at': datetime.now()
            }
            
            return await self.backend.set(key, refund_record)
        except Exception as e:
            raise MemoryError(f"Failed to store refund history for {user_id}: {str(e)}")
    
    async def get_refund_history(self, user_id: str, limit: int = 20) -> List[Dict[str, Any]]:
        """Get refund history"""
        try:
            if hasattr(self.backend, 'query_by_index'):
                # Use index if available
                keys = await self.backend.query_by_index('user_id', user_id)
                refund_keys = [k for k in keys if k.startswith('refund:')]
            else:
                # Fallback to pattern matching
                pattern = f"refund:refund_{user_id}_*"
                refund_keys = await self.backend.keys(pattern)
            
            # Get refunds and sort by creation time
            refunds = []
            for key in refund_keys:
                result = await self.backend.get(key)
                if result:
                    refunds.append(result)
            
            # Sort by created_at descending
            refunds.sort(key=lambda x: x['created_at'], reverse=True)
            
            # Return limited results
            return [r['data'] for r in refunds[:limit]]
        except Exception as e:
            raise MemoryError(f"Failed to get refund history for {user_id}: {str(e)}")
    
    async def get_user_stats(self, user_id: str) -> Dict[str, Any]:
        """Get comprehensive user statistics"""
        try:
            stats = {
                'user_id': user_id,
                'total_conversations': 0,
                'total_support_interactions': 0,
                'total_refunds': 0,
                'last_interaction': None,
                'interaction_types': defaultdict(int),
                'refund_total': 0.0,
                'satisfaction_scores': [],
                'escalation_count': 0
            }
            
            # Get conversation summaries
            summaries = await self.get_conversation_summaries(user_id, limit=100)
            stats['total_conversations'] = len(summaries)
            
            # Get support history
            history = await self.get_support_history(user_id, limit=100)
            stats['total_support_interactions'] = len(history)
            
            for item in history:
                # Count interaction types
                interaction_type = item.get('interaction_type', 'unknown')
                stats['interaction_types'][interaction_type] += 1
                
                # Track satisfaction scores
                satisfaction = item.get('satisfaction_rating')
                if satisfaction:
                    stats['satisfaction_scores'].append(satisfaction)
                
                # Track escalations
                if item.get('escalation_occurred'):
                    stats['escalation_count'] += 1
                
                # Track last interaction
                created_date = item.get('created_date')
                if created_date and (stats['last_interaction'] is None or created_date > stats['last_interaction']):
                    stats['last_interaction'] = created_date
            
            # Get refund history
            refunds = await self.get_refund_history(user_id, limit=100)
            stats['total_refunds'] = len(refunds)
            
            for refund in refunds:
                amount = refund.get('amount', 0)
                stats['refund_total'] += float(amount)
            
            # Calculate average satisfaction
            if stats['satisfaction_scores']:
                stats['average_satisfaction'] = sum(stats['satisfaction_scores']) / len(stats['satisfaction_scores'])
            else:
                stats['average_satisfaction'] = None
            
            # Convert defaultdict to regular dict
            stats['interaction_types'] = dict(stats['interaction_types'])
            
            return stats
        except Exception as e:
            raise MemoryError(f"Failed to get user stats for {user_id}: {str(e)}")
    
    async def cleanup_old_data(self, days_to_keep: int = 365) -> int:
        """Clean up old data beyond retention period"""
        try:
            cutoff_date = datetime.now() - timedelta(days=days_to_keep)
            cleaned_count = 0
            
            # Get all keys
            all_keys = await self.backend.keys()
            
            for key in all_keys:
                try:
                    item = await self.backend.get(key)
                    if item and 'created_at' in item:
                        if item['created_at'] < cutoff_date:
                            # Don't delete user profiles or preferences
                            if not (key.startswith('profile:') or key.startswith('preferences:')):
                                await self.backend.delete(key)
                                cleaned_count += 1
                except Exception:
                    # Skip items that can't be processed
                    continue
            
            return cleaned_count
        except Exception as e:
            raise MemoryError(f"Failed to cleanup old data: {str(e)}")
    
    async def export_user_data(self, user_id: str) -> Dict[str, Any]:
        """Export all data for a user (GDPR compliance)"""
        try:
            export_data = {
                'user_id': user_id,
                'export_timestamp': datetime.now().isoformat(),
                'data': {}
            }
            
            # Get preferences
            preferences = await self.get_user_preferences(user_id)
            if preferences:
                export_data['data']['preferences'] = preferences
            
            # Get profile
            profile = await self.get_user_profile(user_id)
            if profile:
                export_data['data']['profile'] = profile
            
            # Get conversation summaries
            summaries = await self.get_conversation_summaries(user_id, limit=1000)
            if summaries:
                export_data['data']['conversation_summaries'] = summaries
            
            # Get support history
            history = await self.get_support_history(user_id, limit=1000)
            if history:
                export_data['data']['support_history'] = history
            
            # Get refund history
            refunds = await self.get_refund_history(user_id, limit=1000)
            if refunds:
                export_data['data']['refund_history'] = refunds
            
            # Get stats
            stats = await self.get_user_stats(user_id)
            export_data['data']['statistics'] = stats
            
            return export_data
        except Exception as e:
            raise MemoryError(f"Failed to export user data for {user_id}: {str(e)}")
    
    async def delete_user_data(self, user_id: str) -> int:
        """Delete all data for a user (GDPR compliance)"""
        try:
            deleted_count = 0
            
            # Get all user keys
            if hasattr(self.backend, 'query_by_index'):
                keys = await self.backend.query_by_index('user_id', user_id)
            else:
                # Fallback to pattern matching
                patterns = [
                    f"preferences:{user_id}",
                    f"summary:summary_{user_id}_*",
                    f"history:history_{user_id}_*",
                    f"refund:refund_{user_id}_*",
                    f"profile:{user_id}"
                ]
                keys = []
                for pattern in patterns:
                    keys.extend(await self.backend.keys(pattern))
            
            # Delete all keys
            for key in keys:
                try:
                    await self.backend.delete(key)
                    deleted_count += 1
                except Exception:
                    # Continue even if individual deletions fail
                    continue
            
            return deleted_count
        except Exception as e:
            raise MemoryError(f"Failed to delete user data for {user_id}: {str(e)}")
