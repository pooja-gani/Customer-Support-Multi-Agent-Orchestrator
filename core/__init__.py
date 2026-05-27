"""
Core modules for Customer Support Squad
"""

from core.config import settings
from core.state import SupportState
from core.exceptions import SupportSquadError

__all__ = ["settings", "SupportState", "SupportSquadError"]
