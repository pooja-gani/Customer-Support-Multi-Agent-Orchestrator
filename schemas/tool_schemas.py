"""
Tool schemas for structured outputs
"""

from typing import List, Dict, Any, Optional, Union
from datetime import datetime, date
from enum import Enum
from pydantic import Field, BaseModel, validator


class InvoiceInfo(BaseModel):
    """Invoice information schema"""
    
    invoice_id: str = Field(..., description="Invoice ID")
    user_id: str = Field(..., description="User ID")
    amount: float = Field(..., gt=0, description="Invoice amount")
    currency: str = Field("USD", description="Currency code")
    
    issue_date: date = Field(..., description="Invoice issue date")
    due_date: date = Field(..., description="Invoice due date")
    status: str = Field(..., description="Invoice status")
    
    items: List[Dict[str, Any]] = Field(default_factory=list, description="Invoice items")
    payment_method: Optional[str] = Field(None, description="Payment method")
    
    refund_eligible: bool = Field(default=False, description="Whether refund is eligible")
    refund_deadline: Optional[date] = Field(None, description="Refund deadline")
    
    @validator('status')
    def validate_status(cls, v):
        valid_statuses = ['paid', 'pending', 'overdue', 'cancelled', 'refunded']
        if v not in valid_statuses:
            raise ValueError(f'Status must be one of {valid_statuses}')
        return v
    
    @validator('currency')
    def validate_currency(cls, v):
        valid_currencies = ['USD', 'EUR', 'GBP', 'JPY', 'CAD']
        if v not in valid_currencies:
            raise ValueError(f'Currency must be one of {valid_currencies}')
        return v


class RefundRequest(BaseModel):
    """Refund request schema"""
    
    invoice_id: str = Field(..., description="Invoice ID to refund")
    user_id: str = Field(..., description="User ID requesting refund")
    amount: Optional[float] = Field(None, description="Refund amount (None for full refund)")
    reason: str = Field(..., description="Reason for refund")
    
    refund_type: str = Field("full", description="Type of refund (full/partial)")
    priority: str = Field("medium", description="Priority level")
    
    requires_approval: bool = Field(default=False, description="Whether approval is required")
    approval_threshold: float = Field(1000.0, description="Approval threshold amount")
    
    estimated_processing_time: Optional[int] = Field(None, description="Processing time in days")
    
    @validator('refund_type')
    def validate_refund_type(cls, v):
        valid_types = ['full', 'partial']
        if v not in valid_types:
            raise ValueError(f'Refund type must be one of {valid_types}')
        return v
    
    @validator('priority')
    def validate_priority(cls, v):
        valid_priorities = ['low', 'medium', 'high', 'urgent']
        if v not in valid_priorities:
            raise ValueError(f'Priority must be one of {valid_priorities}')
        return v


class RefundResult(BaseModel):
    """Refund result schema"""
    
    success: bool = Field(..., description="Whether refund was successful")
    refund_id: Optional[str] = Field(None, description="Refund ID if successful")
    amount: float = Field(..., description="Refunded amount")
    
    status: str = Field(..., description="Refund status")
    processing_time: Optional[int] = Field(None, description="Processing time in days")
    
    error_message: Optional[str] = Field(None, description="Error message if failed")
    approval_required: bool = Field(default=False, description="Whether approval is required")
    
    @validator('status')
    def validate_status(cls, v):
        valid_statuses = ['approved', 'pending', 'processed', 'rejected', 'cancelled']
        if v not in valid_statuses:
            raise ValueError(f'Status must be one of {valid_statuses}')
        return v


class PasswordResetRequest(BaseModel):
    """Password reset request schema"""
    
    user_id: str = Field(..., description="User ID")
    email: Optional[str] = Field(None, description="Email for verification")
    current_password: Optional[str] = Field(None, description="Current password for verification")
    
    reset_method: str = Field("email", description="Reset method")
    priority: str = Field("medium", description="Priority level")
    
    requires_verification: bool = Field(default=True, description="Whether verification is required")
    verification_code: Optional[str] = Field(None, description="Verification code if provided")
    
    security_flags: List[str] = Field(default_factory=list, description="Security concerns")
    
    @validator('reset_method')
    def validate_reset_method(cls, v):
        valid_methods = ['email', 'sms', 'security_question', 'admin']
        if v not in valid_methods:
            raise ValueError(f'Reset method must be one of {valid_methods}')
        return v
    
    @validator('priority')
    def validate_priority(cls, v):
        valid_priorities = ['low', 'medium', 'high', 'urgent']
        if v not in valid_priorities:
            raise ValueError(f'Priority must be one of {valid_priorities}')
        return v


class EmailUpdateRequest(BaseModel):
    """Email update request schema"""
    
    user_id: str = Field(..., description="User ID")
    current_email: str = Field(..., description="Current email")
    new_email: str = Field(..., description="New email")
    
    verification_method: str = Field("email", description="Verification method")
    priority: str = Field("medium", description="Priority level")
    
    requires_verification: bool = Field(default=True, description="Whether verification is required")
    verification_code: Optional[str] = Field(None, description="Verification code if provided")
    
    security_flags: List[str] = Field(default_factory=list, description="Security concerns")
    
    @validator('verification_method')
    def validate_verification_method(cls, v):
        valid_methods = ['email', 'sms', 'admin']
        if v not in valid_methods:
            raise ValueError(f'Verification method must be one of {valid_methods}')
        return v
    
    @validator('priority')
    def validate_priority(cls, v):
        valid_priorities = ['low', 'medium', 'high', 'urgent']
        if v not in valid_priorities:
            raise ValueError(f'Priority must be one of {valid_priorities}')
        return v


class AccountOperationResult(BaseModel):
    """Account operation result schema"""
    
    success: bool = Field(..., description="Whether operation was successful")
    operation_type: str = Field(..., description="Type of operation")
    
    user_id: str = Field(..., description="User ID")
    timestamp: datetime = Field(default_factory=datetime.now, description="Operation timestamp")
    
    result_message: str = Field(..., description="Result message")
    error_message: Optional[str] = Field(None, description="Error message if failed")
    
    requires_follow_up: bool = Field(default=False, description="Whether follow-up is required")
    follow_up_actions: List[str] = Field(default_factory=list, description="Follow-up actions")
    
    security_notes: List[str] = Field(default_factory=list, description="Security notes")
    
    @validator('operation_type')
    def validate_operation_type(cls, v):
        valid_types = ['password_reset', 'email_update', 'account_info', 'account_deletion']
        if v not in valid_types:
            raise ValueError(f'Operation type must be one of {valid_types}')
        return v


class TechSupportQuery(BaseModel):
    """Tech support query schema"""
    
    query: str = Field(..., description="User query")
    category: str = Field(..., description="Query category")
    product: Optional[str] = Field(None, description="Product name")
    
    error_message: Optional[str] = Field(None, description="Error message")
    context: Dict[str, Any] = Field(default_factory=dict, description="Additional context")
    
    max_results: int = Field(5, description="Maximum results to return")
    include_sources: bool = Field(True, description="Whether to include sources")
    
    @validator('category')
    def validate_category(cls, v):
        valid_categories = ['installation', 'configuration', 'troubleshooting', 'faq', 'documentation']
        if v not in valid_categories:
            raise ValueError(f'Category must be one of {valid_categories}')
        return v


class TechSupportResult(BaseModel):
    """Tech support result schema"""
    
    answer: str = Field(..., description="Answer to the query")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence in answer")
    
    sources: List[Dict[str, Any]] = Field(default_factory=list, description="Source documents")
    citations: List[str] = Field(default_factory=list, description="Citations")
    
    related_topics: List[str] = Field(default_factory=list, description="Related topics")
    follow_up_questions: List[str] = Field(default_factory=list, description="Follow-up questions")
    
    requires_escalation: bool = Field(default=False, description="Whether escalation is needed")
    escalation_reason: Optional[str] = Field(None, description="Reason for escalation")
    
    @validator('confidence')
    def validate_confidence(cls, v):
        if not 0.0 <= v <= 1.0:
            raise ValueError('Confidence must be between 0.0 and 1.0')
        return v


class ToolResult(BaseModel):
    """Generic tool result schema"""
    
    tool_name: str = Field(..., description="Name of the tool")
    success: bool = Field(..., description="Whether tool execution was successful")
    
    result_data: Optional[Dict[str, Any]] = Field(None, description="Result data")
    error_message: Optional[str] = Field(None, description="Error message if failed")
    
    execution_time: float = Field(..., description="Execution time in seconds")
    timestamp: datetime = Field(default_factory=datetime.now, description="Execution timestamp")
    
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return self.model_dump()


class ToolCall(BaseModel):
    """Tool call schema"""
    
    tool_name: str = Field(..., description="Name of the tool to call")
    parameters: Dict[str, Any] = Field(..., description="Parameters for the tool")
    
    timeout: Optional[int] = Field(None, description="Timeout in seconds")
    retry_count: int = Field(0, description="Number of retries attempted")
    max_retries: int = Field(3, description="Maximum retry attempts")
    
    requires_approval: bool = Field(default=False, description="Whether approval is required")
    approval_threshold: Optional[float] = Field(None, description="Approval threshold")
    
    safety_checks: List[str] = Field(default_factory=list, description="Safety checks to perform")
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return self.model_dump()


class SafetyCheckResult(BaseModel):
    """Safety check result schema"""
    
    check_name: str = Field(..., description="Name of the safety check")
    passed: bool = Field(..., description="Whether check passed")
    
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence in result")
    issues: List[str] = Field(default_factory=list, description="Issues found")
    
    recommendations: List[str] = Field(default_factory=list, description="Recommendations")
    requires_action: bool = Field(default=False, description="Whether action is required")
    
    @validator('confidence')
    def validate_confidence(cls, v):
        if not 0.0 <= v <= 1.0:
            raise ValueError('Confidence must be between 0.0 and 1.0')
        return v


class PIIResult(BaseModel):
    """PII detection result schema"""
    
    has_pii: bool = Field(..., description="Whether PII was detected")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence in detection")
    
    pii_types: List[str] = Field(default_factory=list, description="Types of PII detected")
    masked_content: Optional[str] = Field(None, description="Content with PII masked")
    
    locations: List[Dict[str, Any]] = Field(default_factory=list, description="PII locations")
    risk_level: str = Field("low", description="Risk level")
    
    @validator('confidence')
    def validate_confidence(cls, v):
        if not 0.0 <= v <= 1.0:
            raise ValueError('Confidence must be between 0.0 and 1.0')
        return v
    
    @validator('risk_level')
    def validate_risk_level(cls, v):
        valid_levels = ['low', 'medium', 'high', 'critical']
        if v not in valid_levels:
            raise ValueError(f'Risk level must be one of {valid_levels}')
        return v
