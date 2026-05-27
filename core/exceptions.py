"""
Custom exceptions for Customer Support Squad
"""


class SupportSquadError(Exception):
    """Base exception for Customer Support Squad"""
    pass


class ConfigurationError(SupportSquadError):
    """Raised when there's a configuration issue"""
    pass


class MemoryError(SupportSquadError):
    """Raised when there's a memory-related issue"""
    pass


class RAGError(SupportSquadError):
    """Raised when there's a RAG-related issue"""
    pass


class AgentError(SupportSquadError):
    """Raised when there's an agent-related issue"""
    pass


class ToolExecutionError(SupportSquadError):
    """Raised when a tool execution fails"""
    pass


class ValidationError(SupportSquadError):
    """Raised when validation fails"""
    pass


class SafetyError(SupportSquadError):
    """Raised when safety checks fail"""
    pass


class EscalationError(SupportSquadError):
    """Raised when escalation fails"""
    pass


class TimeoutError(SupportSquadError):
    """Raised when operations timeout"""
    pass


class RetryExhaustedError(SupportSquadError):
    """Raised when retry attempts are exhausted"""
    pass


class CostLimitError(SupportSquadError):
    """Raised when cost limits are exceeded"""
    pass
