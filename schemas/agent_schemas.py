"""
Agent schemas for structured outputs
"""

from typing import List, Dict, Any, Optional, Union
from enum import Enum
from datetime import datetime
from pydantic import Field, BaseModel, validator


class SupervisorClassification(BaseModel):
    """Structured output for supervisor classification"""
    
    primary_intent: str = Field(..., description="Primary intent classification")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score")
    
    secondary_intents: List[str] = Field(default_factory=list, description="Secondary intents detected")
    requires_parallel: bool = Field(default=False, description="Whether parallel execution is needed")
    
    entities: Dict[str, Any] = Field(default_factory=dict, description="Extracted entities")
    sentiment: str = Field(..., description="Sentiment analysis (positive/neutral/negative/angry)")
    
    urgency: str = Field("medium", description="Urgency level (low/medium/high/urgent)")
    requires_escalation: bool = Field(default=False, description="Whether immediate escalation is needed")
    escalation_reason: Optional[str] = Field(None, description="Reason for escalation")
    
    safety_flags: List[str] = Field(default_factory=list, description="Safety concerns detected")
    pii_detected: bool = Field(default=False, description="Whether PII was detected")
    
    clarification_needed: bool = Field(default=False, description="Whether clarification is needed")
    clarification_questions: List[str] = Field(default_factory=list, description="Questions to ask user")
    
    @validator('confidence')
    def validate_confidence(cls, v):
        if not 0.0 <= v <= 1.0:
            raise ValueError('Confidence must be between 0.0 and 1.0')
        return v
    
    @validator('primary_intent')
    def validate_primary_intent(cls, v):
        valid_intents = ['billing', 'tech_support', 'account', 'general', 'malicious', 'escalation']
        if v not in valid_intents:
            raise ValueError(f'Primary intent must be one of {valid_intents}')
        return v
    
    @validator('sentiment')
    def validate_sentiment(cls, v):
        valid_sentiments = ['positive', 'neutral', 'negative', 'angry']
        if v not in valid_sentiments:
            raise ValueError(f'Sentiment must be one of {valid_sentiments}')
        return v
    
    @validator('urgency')
    def validate_urgency(cls, v):
        # LLMs sometimes return 'normal' instead of 'medium'
        normalise = {'normal': 'medium', 'critical': 'urgent'}
        v = normalise.get(v, v)
        valid_urgency = ['low', 'medium', 'high', 'urgent']
        if v not in valid_urgency:
            raise ValueError(f'Urgency must be one of {valid_urgency}')
        return v


class BillingRequest(BaseModel):
    """Structured billing request"""
    
    request_type: str = Field(..., description="Type of billing request (refund/inquiry/dispute)")
    invoice_id: Optional[str] = Field(None, description="Invoice ID if specified")
    amount: Optional[float] = Field(None, description="Amount if specified")
    reason: Optional[str] = Field(None, description="Reason for request")
    
    refund_eligible: bool = Field(default=False, description="Whether refund is eligible")
    refund_amount: Optional[float] = Field(None, description="Calculated refund amount")
    
    requires_approval: bool = Field(default=False, description="Whether approval is required")
    approval_threshold: Optional[float] = Field(None, description="Approval threshold amount")
    
    @validator('request_type')
    def validate_request_type(cls, v):
        valid_types = ['refund', 'inquiry', 'dispute']
        if v not in valid_types:
            raise ValueError(f'Request type must be one of {valid_types}')
        return v


class TechSupportRequest(BaseModel):
    """Structured tech support request"""
    
    issue_type: str = Field(..., description="Type of tech issue")
    product: Optional[str] = Field(None, description="Product name")
    error_message: Optional[str] = Field(None, description="Error message if provided")
    steps_taken: List[str] = Field(default_factory=list, description="Steps already taken")
    
    severity: str = Field("medium", description="Severity level (low/medium/high/critical)")
    category: str = Field(..., description="Issue category")
    
    requires_troubleshooting: bool = Field(default=True, description="Whether troubleshooting is needed")
    needs_documentation: bool = Field(default=False, description="Whether documentation is needed")
    
    @validator('issue_type')
    def validate_issue_type(cls, v):
        valid_types = ['installation', 'configuration', 'bug', 'performance', 'feature', 'other']
        if v not in valid_types:
            raise ValueError(f'Issue type must be one of {valid_types}')
        return v
    
    @validator('severity')
    def validate_severity(cls, v):
        valid_severity = ['low', 'medium', 'high', 'critical']
        if v not in valid_severity:
            raise ValueError(f'Severity must be one of {valid_severity}')
        return v


class AccountRequest(BaseModel):
    """Structured account request"""
    
    request_type: str = Field(..., description="Type of account request")
    current_email: Optional[str] = Field(None, description="Current email if updating")
    new_email: Optional[str] = Field(None, description="New email if updating")
    
    requires_verification: bool = Field(default=True, description="Whether verification is needed")
    verification_method: Optional[str] = Field(None, description="Verification method")
    
    security_flags: List[str] = Field(default_factory=list, description="Security concerns")
    
    @validator('request_type')
    def validate_request_type(cls, v):
        valid_types = ['password_reset', 'email_update', 'account_info', 'deletion']
        if v not in valid_types:
            raise ValueError(f'Request type must be one of {valid_types}')
        return v


class AgentResponseSchema(BaseModel):
    """Standardized agent response schema"""
    
    agent_type: str = Field(..., description="Type of agent")
    response_type: str = Field(..., description="Type of response")
    
    content: str = Field(..., description="Main response content")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence in response")
    
    tool_calls_made: List[str] = Field(default_factory=list, description="Tools that were called")
    tool_results: Dict[str, Any] = Field(default_factory=dict, description="Results from tool calls")
    
    citations: List[str] = Field(default_factory=list, description="Source citations")
    sources: List[Dict[str, Any]] = Field(default_factory=list, description="Detailed source information")
    
    next_actions: List[str] = Field(default_factory=list, description="Recommended next actions")
    follow_up_questions: List[str] = Field(default_factory=list, description="Questions for user")
    
    requires_escalation: bool = Field(default=False, description="Whether escalation is needed")
    escalation_reason: Optional[str] = Field(None, description="Reason for escalation")
    
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
    
    @validator('confidence')
    def validate_confidence(cls, v):
        if not 0.0 <= v <= 1.0:
            raise ValueError('Confidence must be between 0.0 and 1.0')
        return v
    
    @validator('agent_type')
    def validate_agent_type(cls, v):
        valid_types = ['supervisor', 'billing', 'tech_support', 'account', 'reviewer', 'escalation']
        if v not in valid_types:
            raise ValueError(f'Agent type must be one of {valid_types}')
        return v


class ReviewerAssessment(BaseModel):
    """Reviewer agent assessment"""
    
    approved: bool = Field(..., description="Whether response is approved")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence in assessment")
    
    issues_found: List[str] = Field(default_factory=list, description="Issues identified")
    severity_scores: Dict[str, int] = Field(default_factory=dict, description="Severity scores for issues")
    
    suggestions: List[str] = Field(default_factory=list, description="Improvement suggestions")
    corrections_needed: List[str] = Field(default_factory=list, description="Corrections required")
    
    requires_escalation: bool = Field(default=False, description="Whether escalation is needed")
    escalation_reason: Optional[str] = Field(None, description="Reason for escalation")
    
    policy_violations: List[str] = Field(default_factory=list, description="Policy violations detected")
    safety_concerns: List[str] = Field(default_factory=list, description="Safety concerns detected")
    
    @validator('confidence')
    def validate_confidence(cls, v):
        if not 0.0 <= v <= 1.0:
            raise ValueError('Confidence must be between 0.0 and 1.0')
        return v


class EscalationRequest(BaseModel):
    """Human escalation request"""
    
    escalation_type: str = Field(..., description="Type of escalation")
    priority: str = Field(..., description="Priority level")
    reason: str = Field(..., description="Reason for escalation")
    
    context: Dict[str, Any] = Field(default_factory=dict, description="Context information")
    previous_attempts: int = Field(0, description="Number of previous attempts")
    
    user_sentiment: str = Field("neutral", description="User sentiment")
    urgency_level: str = Field("medium", description="Urgency level")
    
    required_actions: List[str] = Field(default_factory=list, description="Required actions")
    approval_needed: bool = Field(default=False, description="Whether approval is needed")
    
    @validator('escalation_type')
    def validate_escalation_type(cls, v):
        valid_types = ['refund_approval', 'complex_issue', 'angry_customer', 'safety_concern', 'policy_violation']
        if v not in valid_types:
            raise ValueError(f'Escalation type must be one of {valid_types}')
        return v
    
    @validator('priority')
    def validate_priority(cls, v):
        valid_priorities = ['low', 'medium', 'high', 'urgent']
        if v not in valid_priorities:
            raise ValueError(f'Priority must be one of {valid_priorities}')
        return v
    
    @validator('user_sentiment')
    def validate_user_sentiment(cls, v):
        valid_sentiments = ['positive', 'neutral', 'negative', 'angry']
        if v not in valid_sentiments:
            raise ValueError(f'User sentiment must be one of {valid_sentiments}')
        return v
    
    @validator('urgency_level')
    def validate_urgency_level(cls, v):
        valid_urgency = ['low', 'medium', 'high', 'urgent']
        if v not in valid_urgency:
            raise ValueError(f'Urgency level must be one of {valid_urgency}')
        return v
