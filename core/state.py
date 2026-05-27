"""
Core state management for Customer Support Squad
"""

import asyncio
from datetime import datetime
from typing import Dict, List, Optional, Any, Union
from enum import Enum
from pydantic import Field, BaseModel, validator
from dataclasses import dataclass


class AgentType(str, Enum):
    """Agent types in the system"""
    SUPERVISOR = "supervisor"
    BILLING = "billing"
    TECH_SUPPORT = "tech_support"
    ACCOUNT = "account"
    REVIEWER = "reviewer"
    ESCALATION = "escalation"


class IntentType(str, Enum):
    """Intent types for classification"""
    BILLING = "billing"
    TECH_SUPPORT = "tech_support"
    ACCOUNT = "account"
    GENERAL = "general"
    MALICIOUS = "malicious"
    ESCALATION = "escalation"


class Priority(str, Enum):
    """Priority levels"""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    URGENT = "urgent"


class Status(str, Enum):
    """Status types"""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    ESCALATED = "escalated"
    RETRYING = "retrying"


class ToolCall(BaseModel):
    """Tool call information"""
    name: str
    arguments: Dict[str, Any]
    result: Optional[Any] = None
    error: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.now)


class Intent(BaseModel):
    """Intent classification result"""
    type: IntentType
    confidence: float = Field(ge=0.0, le=1.0)
    description: str
    entities: Dict[str, Any] = Field(default_factory=dict)
    
    @validator('confidence')
    def validate_confidence(cls, v):
        if not 0.0 <= v <= 1.0:
            raise ValueError('Confidence must be between 0.0 and 1.0')
        return v


class Message(BaseModel):
    """Message in the conversation"""
    content: str
    role: str  # user, assistant, system
    timestamp: datetime = Field(default_factory=datetime.now)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class AgentResponse(BaseModel):
    """Response from an agent"""
    agent_type: AgentType
    content: str
    confidence: float = Field(ge=0.0, le=1.0)
    tool_calls: List[ToolCall] = Field(default_factory=list)
    citations: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    execution_time: Optional[float] = None
    status: Status = Status.COMPLETED
    
    @validator('confidence')
    def validate_confidence(cls, v):
        if not 0.0 <= v <= 1.0:
            raise ValueError('Confidence must be between 0.0 and 1.0')
        return v


class ReviewResult(BaseModel):
    """Result from reviewer agent"""
    approved: bool
    confidence: float = Field(ge=0.0, le=1.0)
    issues: List[str] = Field(default_factory=list)
    suggestions: List[str] = Field(default_factory=list)
    requires_escalation: bool = False
    escalation_reason: Optional[str] = None


class MemoryItem(BaseModel):
    """Item stored in memory"""
    key: str
    value: Any
    timestamp: datetime = Field(default_factory=datetime.now)
    ttl: Optional[int] = None  # Time to live in seconds
    metadata: Dict[str, Any] = Field(default_factory=dict)


class SupportState(BaseModel):
    """Main state for the customer support system"""
    
    # Core conversation data
    user_id: str
    conversation_id: str
    messages: List[Message] = Field(default_factory=list)
    current_message: str = ""
    
    # Intent and routing
    intents: List[Intent] = Field(default_factory=list)
    primary_intent: Optional[Intent] = None
    requires_parallel_execution: bool = False
    
    # Agent responses
    agent_responses: Dict[AgentType, AgentResponse] = Field(default_factory=dict)
    current_agent: Optional[AgentType] = None
    
    # Review and escalation
    review_results: List[ReviewResult] = Field(default_factory=list)
    escalation_requested: bool = False
    escalation_reason: Optional[str] = None
    human_review_required: bool = False
    
    # Memory
    short_term_memory: Dict[str, Any] = Field(default_factory=dict)
    long_term_memory: Dict[str, MemoryItem] = Field(default_factory=dict)
    memory_retrieved: bool = False
    
    # Execution tracking
    status: Status = Status.PENDING
    priority: Priority = Priority.MEDIUM
    start_time: datetime = Field(default_factory=datetime.now)
    end_time: Optional[datetime] = None
    execution_time: Optional[float] = None
    
    # Error handling
    errors: List[str] = Field(default_factory=list)
    retry_count: int = 0
    max_retries: int = 3
    
    # Cost and performance tracking
    token_usage: Dict[str, int] = Field(default_factory=dict)
    cost_tracking: Dict[str, float] = Field(default_factory=dict)
    performance_metrics: Dict[str, float] = Field(default_factory=dict)
    
    # Safety and compliance
    safety_checks_passed: bool = True
    pii_detected: bool = False
    content_filtered: bool = False
    
    # Configuration
    metadata: Dict[str, Any] = Field(default_factory=dict)
    
    class Config:
        arbitrary_types_allowed = True
    
    def add_message(self, content: str, role: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        """Add a message to the conversation"""
        message = Message(
            content=content,
            role=role,
            metadata=metadata or {}
        )
        self.messages.append(message)
    
    def add_intent(self, intent: Intent) -> None:
        """Add an intent to the state"""
        self.intents.append(intent)
        if not self.primary_intent or intent.confidence > self.primary_intent.confidence:
            self.primary_intent = intent
    
    def add_agent_response(self, response: AgentResponse) -> None:
        """Add an agent response"""
        self.agent_responses[response.agent_type] = response
    
    def add_error(self, error: str) -> None:
        """Add an error to the state"""
        self.errors.append(error)
    
    def increment_retry(self) -> None:
        """Increment retry count"""
        self.retry_count += 1
    
    def can_retry(self) -> bool:
        """Check if we can retry"""
        return self.retry_count < self.max_retries
    
    def mark_completed(self) -> None:
        """Mark the conversation as completed"""
        self.status = Status.COMPLETED
        self.end_time = datetime.now()
        if self.start_time:
            self.execution_time = (self.end_time - self.start_time).total_seconds()
    
    def mark_failed(self) -> None:
        """Mark the conversation as failed"""
        self.status = Status.FAILED
        self.end_time = datetime.now()
        if self.start_time:
            self.execution_time = (self.end_time - self.start_time).total_seconds()
    
    def mark_escalated(self, reason: str) -> None:
        """Mark the conversation as escalated"""
        self.status = Status.ESCALATED
        self.escalation_requested = True
        self.escalation_reason = reason
        self.end_time = datetime.now()
        if self.start_time:
            self.execution_time = (self.end_time - self.start_time).total_seconds()
    
    def get_agent_response(self, agent_type: AgentType) -> Optional[AgentResponse]:
        """Get response from a specific agent"""
        return self.agent_responses.get(agent_type)
    
    def has_intent(self, intent_type: IntentType) -> bool:
        """Check if a specific intent is present"""
        return any(intent.type == intent_type for intent in self.intents)
    
    def get_intents_by_type(self, intent_type: IntentType) -> List[Intent]:
        """Get all intents of a specific type"""
        return [intent for intent in self.intents if intent.type == intent_type]
    
    def add_memory_item(self, key: str, value: Any, ttl: Optional[int] = None) -> None:
        """Add an item to memory"""
        item = MemoryItem(key=key, value=value, ttl=ttl)
        self.long_term_memory[key] = item
    
    def get_memory_item(self, key: str) -> Optional[MemoryItem]:
        """Get an item from memory"""
        item = self.long_term_memory.get(key)
        if item and item.ttl:
            # Check if TTL has expired
            elapsed = (datetime.now() - item.timestamp).total_seconds()
            if elapsed > item.ttl:
                del self.long_term_memory[key]
                return None
        return item
    
    def add_short_term_memory(self, key: str, value: Any) -> None:
        """Add item to short term memory"""
        self.short_term_memory[key] = value
    
    def get_short_term_memory(self, key: str) -> Optional[Any]:
        """Get item from short term memory"""
        return self.short_term_memory.get(key)
    
    def update_token_usage(self, model: str, tokens: int) -> None:
        """Update token usage tracking"""
        if model not in self.token_usage:
            self.token_usage[model] = 0
        self.token_usage[model] += tokens
    
    def update_cost_tracking(self, category: str, cost: float) -> None:
        """Update cost tracking"""
        if category not in self.cost_tracking:
            self.cost_tracking[category] = 0.0
        self.cost_tracking[category] += cost
    
    def update_performance_metric(self, metric: str, value: float) -> None:
        """Update performance metric"""
        self.performance_metrics[metric] = value


@dataclass
class ExecutionContext:
    """Execution context for agents"""
    state: SupportState
    config: Dict[str, Any]
    tools: Dict[str, Any]
    memory: Any
    logger: Any
