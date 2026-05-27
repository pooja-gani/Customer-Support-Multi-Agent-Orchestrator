"""
Memory manager that coordinates short-term and long-term memory
"""

import asyncio
import hashlib
from typing import Any, Dict, List, Optional, Union
from datetime import datetime, timedelta

from core.config import settings
from core.exceptions import MemoryError
from core.state import SupportState, MemoryItem
from memory.short_term_memory import ShortTermMemory
from memory.long_term_memory import LongTermMemory
from memory.interfaces import MemoryBackend


class MemoryManager:
    """Unified memory manager for Customer Support Squad"""
    
    def __init__(self, 
                 short_term_backend: Optional[MemoryBackend] = None,
                 long_term_backend: Optional[MemoryBackend] = None):
        self.short_term = ShortTermMemory(short_term_backend)
        self.long_term = LongTermMemory(long_term_backend)
        self._started = False
    
    async def start(self) -> None:
        """Start memory systems"""
        if not self._started:
            await self.short_term.start()
            self._started = True
    
    async def stop(self) -> None:
        """Stop memory systems"""
        if self._started:
            await self.short_term.stop()
            self._started = False
    
    async def initialize_conversation(self, state: SupportState) -> None:
        """Initialize conversation with memory data"""
        try:
            user_id = state.user_id
            conversation_id = state.conversation_id
            
            # Load user preferences
            preferences = await self.long_term.get_user_preferences(user_id)
            if preferences:
                state.add_short_term_memory("user_preferences", preferences)
            
            # Load user profile
            profile = await self.long_term.get_user_profile(user_id)
            if profile:
                state.add_short_term_memory("user_profile", profile)
            
            # Load recent conversation summaries
            recent_summaries = await self.long_term.get_conversation_summaries(user_id, limit=5)
            if recent_summaries:
                state.add_short_term_memory("recent_conversations", recent_summaries)
            
            # Load recent support history
            recent_history = await self.long_term.get_support_history(user_id, limit=10)
            if recent_history:
                state.add_short_term_memory("recent_history", recent_history)
            
            # Load refund history
            refund_history = await self.long_term.get_refund_history(user_id, limit=5)
            if refund_history:
                state.add_short_term_memory("refund_history", refund_history)
            
            # Store conversation context in short-term memory
            context = {
                'conversation_id': conversation_id,
                'user_id': user_id,
                'start_time': state.start_time.isoformat(),
                'status': state.status.value
            }
            await self.short_term.store_conversation_context(conversation_id, context)
            
            state.memory_retrieved = True
            
        except Exception as e:
            raise MemoryError(f"Failed to initialize conversation: {str(e)}")
    
    async def store_conversation_summary(self, state: SupportState) -> bool:
        """Store conversation summary to long-term memory"""
        try:
            # Create summary from conversation
            summary = self._create_conversation_summary(state)
            
            # Store to long-term memory
            success = await self.long_term.store_conversation_summary(state.user_id, summary)
            
            if success:
                # Update user profile with interaction count
                await self._update_user_interaction_count(state.user_id)
            
            return success
        except Exception as e:
            raise MemoryError(f"Failed to store conversation summary: {str(e)}")
    
    def _create_conversation_summary(self, state: SupportState) -> Dict[str, Any]:
        """Create conversation summary from state"""
        try:
            # Extract key information
            intents = [intent.type.value for intent in state.intents]
            agents_involved = list(state.agent_responses.keys())
            tools_used = []
            
            for response in state.agent_responses.values():
                tools_used.extend(response.tool_calls_made)
            
            # Calculate sentiment (simple heuristic)
            sentiment = "neutral"
            if any("angry" in msg.content.lower() or "frustrated" in msg.content.lower() 
                   for msg in state.messages if msg.role == "user"):
                sentiment = "negative"
            elif any("thank" in msg.content.lower() or "great" in msg.content.lower()
                     for msg in state.messages if msg.role == "user"):
                sentiment = "positive"
            
            # Create summary
            summary = {
                'conversation_id': state.conversation_id,
                'summary': f"User had {len(intents)} intent(s): {', '.join(intents)}. "
                          f"Handled by agents: {', '.join(agents_involved)}. "
                          f"Status: {state.status.value}.",
                'key_points': [
                    f"Intents detected: {', '.join(intents)}",
                    f"Agents involved: {', '.join(agents_involved)}",
                    f"Tools used: {', '.join(set(tools_used))}",
                    f"Final status: {state.status.value}"
                ],
                'intents_detected': intents,
                'resolutions_provided': self._extract_resolutions(state),
                'sentiment': sentiment,
                'agents_involved': agents_involved,
                'tools_used': list(set(tools_used)),
                'escalation_occurred': state.escalation_requested,
                'escalation_reason': state.escalation_reason,
                'start_time': state.start_time,
                'end_time': state.end_time or datetime.now(),
                'duration_minutes': state.execution_time or 0,
                'follow_up_required': self._requires_follow_up(state),
                'follow_up_actions': self._extract_follow_up_actions(state)
            }
            
            return summary
        except Exception as e:
            raise MemoryError(f"Failed to create conversation summary: {str(e)}")
    
    def _extract_resolutions(self, state: SupportState) -> List[str]:
        """Extract resolutions provided during conversation"""
        resolutions = []
        
        for response in state.agent_responses.values():
            if response.status.value == "completed":
                resolutions.append(f"{response.agent_type.value}: {response.content[:100]}...")
        
        return resolutions
    
    def _requires_follow_up(self, state: SupportState) -> bool:
        """Check if follow-up is required"""
        # Check for escalation
        if state.escalation_requested:
            return True
        
        # Check for incomplete tasks
        for response in state.agent_responses.values():
            if response.status.value in ["failed", "retrying"]:
                return True
        
        # Check for specific keywords in messages
        for msg in state.messages:
            if any(keyword in msg.content.lower() for keyword in ["follow up", "call back", "contact me"]):
                return True
        
        return False
    
    def _extract_follow_up_actions(self, state: SupportState) -> List[str]:
        """Extract follow-up actions needed"""
        actions = []
        
        if state.escalation_requested:
            actions.append(f"Handle escalation: {state.escalation_reason}")
        
        for response in state.agent_responses.values():
            if response.next_actions:
                actions.extend(response.next_actions)
        
        return actions
    
    async def _update_user_interaction_count(self, user_id: str) -> None:
        """Update user interaction count in profile"""
        try:
            profile = await self.long_term.get_user_profile(user_id) or {}
            
            current_count = profile.get('total_interactions', 0)
            profile['total_interactions'] = current_count + 1
            profile['last_interaction'] = datetime.now()
            
            await self.long_term.update_user_profile(user_id, profile)
        except Exception as e:
            # Don't fail the whole operation for profile update issues
            print(f"Failed to update interaction count: {e}")
    
    async def store_agent_state(self, agent_id: str, state: Dict[str, Any]) -> bool:
        """Store agent state in short-term memory"""
        return await self.short_term.store_agent_state(agent_id, state)
    
    async def get_agent_state(self, agent_id: str) -> Optional[Dict[str, Any]]:
        """Get agent state from short-term memory"""
        return await self.short_term.get_agent_state(agent_id)
    
    async def cache_routing_result(self, query: str, result: Dict[str, Any], ttl: int = 1800) -> bool:
        """Cache routing result"""
        query_hash = hashlib.md5(query.encode()).hexdigest()
        return await self.short_term.store_routing_cache(query_hash, result, ttl)
    
    async def get_cached_routing_result(self, query: str) -> Optional[Dict[str, Any]]:
        """Get cached routing result"""
        query_hash = hashlib.md5(query.encode()).hexdigest()
        return await self.short_term.get_routing_cache(query_hash)
    
    async def store_tool_result(self, tool_call_id: str, result: Dict[str, Any], ttl: int = 3600) -> bool:
        """Store tool execution result"""
        return await self.short_term.store_tool_result(tool_call_id, result, ttl)
    
    async def get_tool_result(self, tool_call_id: str) -> Optional[Dict[str, Any]]:
        """Get tool execution result"""
        return await self.short_term.get_tool_result(tool_call_id)
    
    async def store_session_data(self, session_id: str, data: Dict[str, Any], ttl: int = 7200) -> bool:
        """Store session data"""
        return await self.short_term.store_session_data(session_id, data, ttl)
    
    async def get_session_data(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Get session data"""
        return await self.short_term.get_session_data(session_id)
    
    async def update_user_preferences(self, user_id: str, preferences: Dict[str, Any]) -> bool:
        """Update user preferences"""
        return await self.long_term.store_user_preferences(user_id, preferences)
    
    async def get_user_preferences(self, user_id: str) -> Optional[Dict[str, Any]]:
        """Get user preferences"""
        return await self.long_term.get_user_preferences(user_id)
    
    async def store_support_interaction(self, user_id: str, interaction: Dict[str, Any]) -> bool:
        """Store support interaction"""
        return await self.long_term.store_support_history(user_id, interaction)
    
    async def get_user_support_history(self, user_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        """Get user support history"""
        return await self.long_term.get_support_history(user_id, limit)
    
    async def store_refund_record(self, user_id: str, refund_data: Dict[str, Any]) -> bool:
        """Store refund record"""
        return await self.long_term.store_refund_history(user_id, refund_data)
    
    async def get_user_refund_history(self, user_id: str, limit: int = 20) -> List[Dict[str, Any]]:
        """Get user refund history"""
        return await self.long_term.get_refund_history(user_id, limit)
    
    async def search_user_memory(self, user_id: str, query: str, limit: int = 10) -> List[Dict[str, Any]]:
        """Search through user memory"""
        return await self.long_term.search_memory(user_id, query, limit)
    
    async def get_user_statistics(self, user_id: str) -> Dict[str, Any]:
        """Get comprehensive user statistics"""
        return await self.long_term.get_user_stats(user_id)
    
    async def update_user_profile(self, user_id: str, profile_data: Dict[str, Any]) -> bool:
        """Update user profile"""
        return await self.long_term.update_user_profile(user_id, profile_data)
    
    async def get_user_profile(self, user_id: str) -> Optional[Dict[str, Any]]:
        """Get user profile"""
        return await self.long_term.get_user_profile(user_id)
    
    async def check_rate_limit(self, user_id: str, window_minutes: int = 60, max_requests: int = 100) -> Dict[str, Any]:
        """Check and update rate limiting"""
        try:
            rate_data = await self.short_term.get_rate_limit_data(user_id)
            
            current_time = datetime.now()
            window_start = current_time - timedelta(minutes=window_minutes)
            
            if not rate_data:
                # First request in window
                rate_data = {
                    'requests': [current_time],
                    'count': 1,
                    'window_start': window_start
                }
            else:
                # Clean old requests outside window
                rate_data['requests'] = [
                    req_time for req_time in rate_data['requests']
                    if req_time > window_start
                ]
                
                # Add current request
                rate_data['requests'].append(current_time)
                rate_data['count'] = len(rate_data['requests'])
                rate_data['window_start'] = window_start
            
            # Store updated rate data
            await self.short_term.store_rate_limit_data(user_id, rate_data, ttl=window_minutes * 60)
            
            # Check if rate limited
            is_limited = rate_data['count'] > max_requests
            reset_time = max(rate_data['requests']) + timedelta(minutes=window_minutes) if rate_data['requests'] else current_time
            
            return {
                'allowed': not is_limited,
                'current_count': rate_data['count'],
                'max_requests': max_requests,
                'window_minutes': window_minutes,
                'reset_time': reset_time,
                'retry_after': (reset_time - current_time).total_seconds() if is_limited else 0
            }
        except Exception as e:
            raise MemoryError(f"Failed to check rate limit for user {user_id}: {str(e)}")
    
    async def get_memory_health(self) -> Dict[str, Any]:
        """Get health status of memory systems"""
        try:
            short_term_health = await self.short_term.health_check()
            
            # Test long-term memory operations
            test_user_id = "health_check_user"
            test_data = {"test": True, "timestamp": datetime.now().isoformat()}
            
            # Test store and retrieve
            store_success = await self.long_term.store_user_preferences(test_user_id, test_data)
            retrieved_data = await self.long_term.get_user_preferences(test_user_id)
            retrieve_success = retrieved_data == test_data
            
            # Clean up test data
            await self.long_term.backend.delete(f"preferences:{test_user_id}")
            
            long_term_health = {
                'status': 'healthy' if store_success and retrieve_success else 'unhealthy',
                'operations_test': {
                    'store': store_success,
                    'retrieve': retrieve_success
                },
                'backend_type': type(self.long_term.backend).__name__
            }
            
            return {
                'overall_status': 'healthy' if (short_term_health['status'] == 'healthy' and 
                                              long_term_health['status'] == 'healthy') else 'unhealthy',
                'short_term': short_term_health,
                'long_term': long_term_health,
                'manager_started': self._started
            }
        except Exception as e:
            return {
                'overall_status': 'error',
                'error': str(e),
                'manager_started': self._started
            }
    
    async def cleanup_expired_data(self) -> Dict[str, int]:
        """Clean up expired data from both memory systems"""
        try:
            short_term_cleaned = await self.short_term.clear_expired_data()
            long_term_cleaned = await self.long_term.cleanup_old_data(days_to_keep=365)
            
            return {
                'short_term_cleaned': short_term_cleaned,
                'long_term_cleaned': long_term_cleaned,
                'total_cleaned': short_term_cleaned + long_term_cleaned
            }
        except Exception as e:
            raise MemoryError(f"Failed to cleanup expired data: {str(e)}")
    
    async def export_user_data(self, user_id: str) -> Dict[str, Any]:
        """Export all user data (GDPR compliance)"""
        return await self.long_term.export_user_data(user_id)
    
    async def delete_user_data(self, user_id: str) -> Dict[str, Any]:
        """Delete all user data (GDPR compliance)"""
        try:
            deleted_count = await self.long_term.delete_user_data(user_id)
            
            # Also clean up short-term memory for this user
            # (Short-term memory is temporary, but we'll clean any session data)
            session_pattern = f"session:*{user_id}*"
            session_keys = await self.short_term.backend.keys(session_pattern)
            
            for key in session_keys:
                await self.short_term.backend.delete(key)
            
            return {
                'user_id': user_id,
                'long_term_deleted': deleted_count,
                'short_term_sessions_cleaned': len(session_keys),
                'total_deleted': deleted_count + len(session_keys)
            }
        except Exception as e:
            raise MemoryError(f"Failed to delete user data for {user_id}: {str(e)}")
    
    async def get_system_stats(self) -> Dict[str, Any]:
        """Get comprehensive system statistics"""
        try:
            short_term_stats = await self.short_term.get_memory_stats()
            
            # Get long-term stats (approximate)
            all_keys = await self.long_term.backend.keys()
            
            # Count by type
            type_counts = {}
            user_count = set()
            
            for key in all_keys:
                try:
                    item = await self.long_term.backend.get(key)
                    if item:
                        # Count by type
                        item_type = item.get('type', 'unknown')
                        type_counts[item_type] = type_counts.get(item_type, 0) + 1
                        
                        # Count unique users
                        if 'user_id' in item:
                            user_count.add(item['user_id'])
                except Exception:
                    continue
            
            return {
                'short_term': short_term_stats,
                'long_term': {
                    'total_items': len(all_keys),
                    'type_breakdown': type_counts,
                    'unique_users': len(user_count),
                    'backend_type': type(self.long_term.backend).__name__
                },
                'manager_status': {
                    'started': self._started,
                    'health': await self.get_memory_health()
                }
            }
        except Exception as e:
            raise MemoryError(f"Failed to get system stats: {str(e)}")
