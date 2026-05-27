"""
Customer Support Squad - Enterprise Multi-Agent Customer Support System

A production-grade, scalable, and modular multi-agent customer support platform
built with LangGraph, featuring supervisor-based orchestration, RAG, memory systems,
and comprehensive observability.
"""

__version__ = "0.1.0"
__author__ = "Customer Support Team"
__email__ = "support@example.com"

from core.config import settings
from core.state import SupportState

__all__ = ["settings", "SupportState"]
