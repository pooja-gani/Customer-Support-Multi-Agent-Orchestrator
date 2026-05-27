"""
Memory schemas for structured outputs
"""

from typing import List, Dict, Any, Optional, Union
from datetime import datetime, date
from enum import Enum
from pydantic import Field, BaseModel, validator


class UserPreferences(BaseModel):
    """User preferences schema"""
    
    user_id: str = Field(..., description="User ID")
    preferred_language: str = Field("en", description="Preferred language")
    preferred_contact_method: str = Field("email", description="Preferred contact method")
    
    communication_style: str = Field("formal", description="Communication style")
    timezone: str = Field("UTC", description="User timezone")
    
    notification_preferences: Dict[str, bool] = Field(default_factory=dict, description="Notification preferences")
    privacy_settings: Dict[str, Any] = Field(default_factory=dict, description="Privacy settings")
    
    last_updated: datetime = Field(default_factory=datetime.now, description="Last update timestamp")
    version: int = Field(1, description="Preferences version")
    
    @validator('preferred_language')
    def validate_language(cls, v):
        valid_languages = ['en', 'es', 'fr', 'de', 'it', 'pt', 'zh', 'ja']
        if v not in valid_languages:
            raise ValueError(f'Preferred language must be one of {valid_languages}')
        return v
    
    @validator('preferred_contact_method')
    def validate_contact_method(cls, v):
        valid_methods = ['email', 'phone', 'sms', 'chat', 'mail']
        if v not in valid_methods:
            raise ValueError(f'Preferred contact method must be one of {valid_methods}')
        return v
    
    @validator('communication_style')
    def validate_communication_style(cls, v):
        valid_styles = ['formal', 'casual', 'friendly', 'professional']
        if v not in valid_styles:
            raise ValueError(f'Communication style must be one of {valid_styles}')
        return v


class ConversationSummary(BaseModel):
    """Conversation summary schema"""
    
    conversation_id: str = Field(..., description="Conversation ID")
    user_id: str = Field(..., description="User ID")
    
    summary: str = Field(..., description="Conversation summary")
    key_points: List[str] = Field(default_factory=list, description="Key points discussed")
    
    intents_detected: List[str] = Field(default_factory=list, description="Intents detected")
    resolutions_provided: List[str] = Field(default_factory=list, description="Resolutions provided")
    
    sentiment: str = Field("neutral", description="Overall sentiment")
    satisfaction_score: Optional[float] = Field(None, description="Satisfaction score")
    
    agents_involved: List[str] = Field(default_factory=list, description="Agents involved")
    tools_used: List[str] = Field(default_factory=list, description="Tools used")
    
    escalation_occurred: bool = Field(default=False, description="Whether escalation occurred")
    escalation_reason: Optional[str] = Field(None, description="Reason for escalation")
    
    start_time: datetime = Field(..., description="Conversation start time")
    end_time: datetime = Field(..., description="Conversation end time")
    duration_minutes: float = Field(..., description="Duration in minutes")
    
    follow_up_required: bool = Field(default=False, description="Whether follow-up is required")
    follow_up_actions: List[str] = Field(default_factory=list, description="Follow-up actions")
    
    created_at: datetime = Field(default_factory=datetime.now, description="Summary creation time")
    
    @validator('sentiment')
    def validate_sentiment(cls, v):
        valid_sentiments = ['positive', 'neutral', 'negative', 'angry']
        if v not in valid_sentiments:
            raise ValueError(f'Sentiment must be one of {valid_sentiments}')
        return v
    
    @validator('satisfaction_score')
    def validate_satisfaction_score(cls, v):
        if v is not None and not 1.0 <= v <= 5.0:
            raise ValueError('Satisfaction score must be between 1.0 and 5.0')
        return v


class RefundHistory(BaseModel):
    """Refund history schema"""
    
    user_id: str = Field(..., description="User ID")
    refund_id: str = Field(..., description="Refund ID")
    
    invoice_id: str = Field(..., description="Original invoice ID")
    amount: float = Field(..., gt=0, description="Refund amount")
    currency: str = Field("USD", description="Currency")
    
    reason: str = Field(..., description="Refund reason")
    category: str = Field(..., description="Refund category")
    
    status: str = Field(..., description="Refund status")
    request_date: date = Field(..., description="Refund request date")
    
    processing_date: Optional[date] = Field(None, description="Processing date")
    completion_date: Optional[date] = Field(None, description="Completion date")
    
    approved_by: Optional[str] = Field(None, description="Approved by")
    processing_time_days: Optional[int] = Field(None, description="Processing time in days")
    
    escalation_required: bool = Field(default=False, description="Whether escalation was required")
    escalation_reason: Optional[str] = Field(None, description="Escalation reason")
    
    notes: List[str] = Field(default_factory=list, description="Additional notes")
    
    @validator('currency')
    def validate_currency(cls, v):
        valid_currencies = ['USD', 'EUR', 'GBP', 'JPY', 'CAD']
        if v not in valid_currencies:
            raise ValueError(f'Currency must be one of {valid_currencies}')
        return v
    
    @validator('status')
    def validate_status(cls, v):
        valid_statuses = ['requested', 'approved', 'pending', 'processed', 'completed', 'rejected', 'cancelled']
        if v not in valid_statuses:
            raise ValueError(f'Status must be one of {valid_statuses}')
        return v
    
    @validator('category')
    def validate_category(cls, v):
        valid_categories = ['service_issue', 'product_defect', 'billing_error', 'customer_dissatisfaction', 'policy_exception']
        if v not in valid_categories:
            raise ValueError(f'Category must be one of {valid_categories}')
        return v


class SupportHistory(BaseModel):
    """Support history schema"""
    
    user_id: str = Field(..., description="User ID")
    interaction_id: str = Field(..., description="Interaction ID")
    
    interaction_type: str = Field(..., description="Type of interaction")
    category: str = Field(..., description="Interaction category")
    
    description: str = Field(..., description="Interaction description")
    resolution: Optional[str] = Field(None, description="Resolution provided")
    
    status: str = Field(..., description="Interaction status")
    priority: str = Field("medium", description="Priority level")
    
    agent_type: str = Field(..., description="Agent type that handled interaction")
    escalation_occurred: bool = Field(default=False, description="Whether escalation occurred")
    
    satisfaction_rating: Optional[float] = Field(None, description="Satisfaction rating")
    feedback: Optional[str] = Field(None, description="User feedback")
    
    created_date: datetime = Field(..., description="Interaction creation date")
    resolved_date: Optional[datetime] = Field(None, description="Resolution date")
    
    tags: List[str] = Field(default_factory=list, description="Tags")
    notes: List[str] = Field(default_factory=list, description="Additional notes")
    
    @validator('interaction_type')
    def validate_interaction_type(cls, v):
        valid_types = ['inquiry', 'complaint', 'request', 'incident', 'escalation']
        if v not in valid_types:
            raise ValueError(f'Interaction type must be one of {valid_types}')
        return v
    
    @validator('category')
    def validate_category(cls, v):
        valid_categories = ['billing', 'technical', 'account', 'general', 'product', 'service']
        if v not in valid_categories:
            raise ValueError(f'Category must be one of {valid_categories}')
        return v
    
    @validator('status')
    def validate_status(cls, v):
        valid_statuses = ['open', 'in_progress', 'resolved', 'closed', 'escalated', 'cancelled']
        if v not in valid_statuses:
            raise ValueError(f'Status must be one of {valid_statuses}')
        return v
    
    @validator('priority')
    def validate_priority(cls, v):
        valid_priorities = ['low', 'medium', 'high', 'urgent']
        if v not in valid_priorities:
            raise ValueError(f'Priority must be one of {valid_priorities}')
        return v
    
    @validator('agent_type')
    def validate_agent_type(cls, v):
        valid_agents = ['billing', 'tech_support', 'account', 'supervisor', 'escalation']
        if v not in valid_agents:
            raise ValueError(f'Agent type must be one of {valid_agents}')
        return v
    
    @validator('satisfaction_rating')
    def validate_satisfaction_rating(cls, v):
        if v is not None and not 1.0 <= v <= 5.0:
            raise ValueError('Satisfaction rating must be between 1.0 and 5.0')
        return v


class UserProfile(BaseModel):
    """User profile schema"""
    
    user_id: str = Field(..., description="User ID")
    
    basic_info: Dict[str, Any] = Field(default_factory=dict, description="Basic user information")
    preferences: UserPreferences = Field(..., description="User preferences")
    
    support_history: List[SupportHistory] = Field(default_factory=list, description="Support interactions")
    refund_history: List[RefundHistory] = Field(default_factory=list, description="Refund history")
    
    conversation_summaries: List[ConversationSummary] = Field(default_factory=list, description="Past conversations")
    
    risk_score: float = Field(0.0, ge=0.0, le=1.0, description="User risk score")
    loyalty_score: float = Field(0.0, ge=0.0, le=1.0, description="User loyalty score")
    
    last_interaction: Optional[datetime] = Field(None, description="Last interaction timestamp")
    total_interactions: int = Field(0, description="Total number of interactions")
    
    flags: List[str] = Field(default_factory=list, description="User flags")
    notes: List[str] = Field(default_factory=list, description="Internal notes")
    
    created_at: datetime = Field(default_factory=datetime.now, description="Profile creation time")
    updated_at: datetime = Field(default_factory=datetime.now, description="Last update time")
    
    @validator('risk_score')
    def validate_risk_score(cls, v):
        if not 0.0 <= v <= 1.0:
            raise ValueError('Risk score must be between 0.0 and 1.0')
        return v
    
    @validator('loyalty_score')
    def validate_loyalty_score(cls, v):
        if not 0.0 <= v <= 1.0:
            raise ValueError('Loyalty score must be between 0.0 and 1.0')
        return v


class MemoryQuery(BaseModel):
    """Memory query schema"""
    
    user_id: str = Field(..., description="User ID")
    query_type: str = Field(..., description="Type of memory query")
    
    filters: Dict[str, Any] = Field(default_factory=dict, description="Query filters")
    time_range: Optional[Dict[str, datetime]] = Field(None, description="Time range filter")
    
    limit: int = Field(10, description="Maximum results to return")
    include_archived: bool = Field(False, description="Whether to include archived data")
    
    @validator('query_type')
    def validate_query_type(cls, v):
        valid_types = ['preferences', 'history', 'conversations', 'refunds', 'profile', 'all']
        if v not in valid_types:
            raise ValueError(f'Query type must be one of {valid_types}')
        return v


class MemoryResult(BaseModel):
    """Memory query result schema"""
    
    query_type: str = Field(..., description="Type of query performed")
    results: List[Dict[str, Any]] = Field(default_factory=list, description="Query results")
    
    total_count: int = Field(0, description="Total number of results")
    has_more: bool = Field(default=False, description="Whether more results exist")
    
    query_time_ms: float = Field(..., description="Query execution time in milliseconds")
    cache_hit: bool = Field(default=False, description="Whether result was from cache")
    
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
    
    @validator('query_time_ms')
    def validate_query_time(cls, v):
        if v < 0:
            raise ValueError('Query time must be non-negative')
        return v
