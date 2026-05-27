"""
Human Escalation Agent – interrupt/resume, approval queue, escalation logs.
"""

import json
import logging
import uuid
from typing import Any, Dict, List, Optional
from datetime import datetime

from core.config import settings
from core.state import AgentType, Status
from schemas.agent_schemas import EscalationRequest
from agents.base_agent import BaseAgent

logger = logging.getLogger(__name__)

# In-memory escalation queue (production would use a persistent store)
_ESCALATION_QUEUE: List[Dict[str, Any]] = []
_ESCALATION_LOG: List[Dict[str, Any]] = []


class EscalationAgent(BaseAgent):
    """Handles human-in-the-loop escalation, approval queue, and logging."""

    def __init__(self) -> None:
        super().__init__(agent_type=AgentType.ESCALATION)

    async def process(self, state: Dict[str, Any]) -> Dict[str, Any]:
        reason = state.get("escalation_reason") or "Unknown reason"
        user_id = state.get("user_id", "unknown")
        conversation_id = state.get("conversation_id", "unknown")
        sentiment = state.get("metadata", {}).get("sentiment", "neutral")
        urgency = state.get("metadata", {}).get("urgency", "medium")

        # Determine escalation type
        escalation_type = self._determine_escalation_type(state)

        # Determine priority
        priority = self._determine_priority(state, sentiment, urgency)

        # Build escalation request
        escalation = EscalationRequest(
            escalation_type=escalation_type,
            priority=priority,
            reason=reason,
            context={
                "user_id": user_id,
                "conversation_id": conversation_id,
                "intents": [i.get("type", "unknown") for i in state.get("intents", [])],
                "agent_responses_summary": {
                    k: v.get("content", "")[:200] if isinstance(v, dict) else str(v)[:200]
                    for k, v in state.get("agent_responses", {}).items()
                },
                "review_issues": [
                    issue
                    for review in state.get("review_results", [])
                    for issue in (review.get("issues", []) if isinstance(review, dict) else [])
                ],
                "errors": state.get("errors", []),
            },
            previous_attempts=state.get("retry_count", 0),
            user_sentiment=sentiment if sentiment in ("positive", "neutral", "negative", "angry") else "neutral",
            urgency_level=urgency if urgency in ("low", "medium", "high", "urgent") else "medium",
            required_actions=self._determine_required_actions(state),
            approval_needed=self._needs_approval(state),
        )

        # Create queue entry
        queue_entry = self._create_queue_entry(escalation, state)
        _ESCALATION_QUEUE.append(queue_entry)

        # Log escalation
        log_entry = self._create_log_entry(escalation, state)
        _ESCALATION_LOG.append(log_entry)

        # Build response
        agent_resp = self.build_agent_response(
            content=self._build_escalation_message(escalation, queue_entry["ticket_id"]),
            confidence=1.0,
            status=Status.ESCALATED,
            metadata={
                "escalation_ticket_id": queue_entry["ticket_id"],
                "escalation_type": escalation_type,
                "priority": priority,
                "approval_needed": escalation.approval_needed,
                "queue_position": len(_ESCALATION_QUEUE),
            },
        )
        state.setdefault("agent_responses", {})[self.agent_type.value] = agent_resp.dict()
        state["status"] = Status.ESCALATED.value
        state["human_review_required"] = True

        logger.info(
            "Escalation created: ticket=%s  type=%s  priority=%s",
            queue_entry["ticket_id"],
            escalation_type,
            priority,
        )
        return state

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _determine_escalation_type(self, state: Dict[str, Any]) -> str:
        reason = (state.get("escalation_reason") or "").lower()
        if "refund" in reason or "billing" in reason:
            return "refund_approval"
        if "safety" in reason or "malicious" in reason:
            return "safety_concern"
        if "angry" in reason or "sentiment" in reason:
            return "angry_customer"
        if "policy" in reason or "violation" in reason:
            return "policy_violation"
        return "complex_issue"

    def _determine_priority(self, state: Dict[str, Any], sentiment: str, urgency: str) -> str:
        if sentiment == "angry" or urgency == "urgent":
            return "urgent"
        if urgency == "high":
            return "high"
        if state.get("retry_count", 0) >= 2:
            return "high"
        return "medium"

    def _needs_approval(self, state: Dict[str, Any]) -> bool:
        # Check if any billing response mentions large refund
        for resp in state.get("agent_responses", {}).values():
            meta = resp.get("metadata", {}) if isinstance(resp, dict) else {}
            if meta.get("requires_escalation"):
                return True
        return False

    def _determine_required_actions(self, state: Dict[str, Any]) -> List[str]:
        actions: List[str] = []
        reason = (state.get("escalation_reason") or "").lower()
        if "refund" in reason:
            actions.append("Review and approve/deny refund request")
        if "safety" in reason or "malicious" in reason:
            actions.append("Review safety concern and take appropriate action")
        if "angry" in reason:
            actions.append("Contact customer directly to resolve frustration")
        actions.append("Review conversation history and agent responses")
        actions.append("Provide resolution or additional guidance")
        return actions

    def _create_queue_entry(self, escalation: EscalationRequest, state: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "ticket_id": f"ESC-{uuid.uuid4().hex[:8].upper()}",
            "created_at": datetime.now().isoformat(),
            "user_id": state.get("user_id", "unknown"),
            "conversation_id": state.get("conversation_id", "unknown"),
            "escalation_type": escalation.escalation_type,
            "priority": escalation.priority,
            "reason": escalation.reason,
            "status": "pending_review",
            "assigned_to": None,
            "approval_needed": escalation.approval_needed,
            "required_actions": escalation.required_actions,
            "context": escalation.context,
        }

    def _create_log_entry(self, escalation: EscalationRequest, state: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "log_id": f"LOG-{uuid.uuid4().hex[:8].upper()}",
            "timestamp": datetime.now().isoformat(),
            "user_id": state.get("user_id", "unknown"),
            "conversation_id": state.get("conversation_id", "unknown"),
            "escalation_type": escalation.escalation_type,
            "priority": escalation.priority,
            "reason": escalation.reason,
            "sentiment": escalation.user_sentiment,
            "urgency": escalation.urgency_level,
            "previous_attempts": escalation.previous_attempts,
        }

    def _build_escalation_message(self, escalation: EscalationRequest, ticket_id: str) -> str:
        return (
            f"Your request has been escalated to our specialist team.\n\n"
            f"**Escalation Ticket:** {ticket_id}\n"
            f"**Priority:** {escalation.priority}\n"
            f"**Reason:** {escalation.reason}\n\n"
            f"A support specialist will review your case shortly. "
            f"Expected response time based on priority:\n"
            f"- Urgent: within 1 hour\n"
            f"- High: within 4 hours\n"
            f"- Medium: within 24 hours\n\n"
            f"We apologize for the inconvenience and appreciate your patience."
        )

    # ------------------------------------------------------------------
    # Queue / log accessors (used by API & evaluation)
    # ------------------------------------------------------------------

    @staticmethod
    def get_escalation_queue() -> List[Dict[str, Any]]:
        return list(_ESCALATION_QUEUE)

    @staticmethod
    def get_escalation_log() -> List[Dict[str, Any]]:
        return list(_ESCALATION_LOG)

    @staticmethod
    def approve_escalation(ticket_id: str, approved_by: str, notes: str = "") -> bool:
        for entry in _ESCALATION_QUEUE:
            if entry["ticket_id"] == ticket_id:
                entry["status"] = "approved"
                entry["assigned_to"] = approved_by
                entry["resolution_notes"] = notes
                entry["resolved_at"] = datetime.now().isoformat()
                _ESCALATION_LOG.append({
                    "log_id": f"LOG-{uuid.uuid4().hex[:8].upper()}",
                    "timestamp": datetime.now().isoformat(),
                    "ticket_id": ticket_id,
                    "action": "approved",
                    "approved_by": approved_by,
                    "notes": notes,
                })
                return True
        return False

    @staticmethod
    def reject_escalation(ticket_id: str, rejected_by: str, reason: str = "") -> bool:
        for entry in _ESCALATION_QUEUE:
            if entry["ticket_id"] == ticket_id:
                entry["status"] = "rejected"
                entry["assigned_to"] = rejected_by
                entry["rejection_reason"] = reason
                entry["resolved_at"] = datetime.now().isoformat()
                _ESCALATION_LOG.append({
                    "log_id": f"LOG-{uuid.uuid4().hex[:8].upper()}",
                    "timestamp": datetime.now().isoformat(),
                    "ticket_id": ticket_id,
                    "action": "rejected",
                    "rejected_by": rejected_by,
                    "reason": reason,
                })
                return True
        return False

    @staticmethod
    def clear_queues() -> None:
        _ESCALATION_QUEUE.clear()
        _ESCALATION_LOG.clear()
