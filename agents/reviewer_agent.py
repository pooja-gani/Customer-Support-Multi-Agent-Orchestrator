"""
Reviewer / Critic Agent – quality-gate that checks every agent response.
"""

import json
import logging
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from core.config import settings
from core.state import AgentType, ReviewResult, Status
from agents.base_agent import BaseAgent

logger = logging.getLogger(__name__)

REVIEWER_SYSTEM_PROMPT = """\
You are the Quality-Reviewer Agent.
You receive the user message and one or more agent responses.
Your job is to evaluate each response for:

1. **Hallucinations** – claims not backed by tool results or documents.
2. **Policy violations** – e.g. refund > $1000 approved without human check.
3. **Unsafe actions** – anything that could cause harm or data exposure.
4. **Missing citations** – tech-support answers without source references (billing/account agents do NOT need citations).

Important guidelines:
- APPROVE the response if the agent addressed the user's request reasonably, even if the answer is brief.
- Only REJECT if there is a clear factual error, policy violation, or safety concern.
- Do NOT reject a response just because it is short or could be more detailed.
- Do NOT set requires_escalation unless there is a genuine safety or policy issue.
- Billing and account agents do not need citations – only tech-support does.

Respond with ONLY valid JSON:
{
  "approved": <bool>,
  "confidence": <0-1>,
  "issues": ["<issue>", ...],
  "suggestions": ["<suggestion>", ...],
  "requires_escalation": <bool>,
  "escalation_reason": null or "<reason>"
}
"""


class ReviewerAgent(BaseAgent):
    """Quality-gate agent that validates worker-agent outputs."""

    def __init__(self) -> None:
        super().__init__(agent_type=AgentType.REVIEWER, model_name=settings.reasoning_model)

    async def process(self, state: Dict[str, Any]) -> Dict[str, Any]:
        user_message = state.get("current_message", "")
        agent_responses = state.get("agent_responses", {})

        if not agent_responses:
            # Nothing to review
            review = ReviewResult(
                approved=True,
                confidence=1.0,
                issues=[],
                suggestions=["No agent responses to review"],
            )
            state.setdefault("review_results", []).append(review.dict())
            return state

        # Build a summary of what each agent produced
        response_summaries: List[str] = []
        for agent_name, resp in agent_responses.items():
            content = resp.get("content", "") if isinstance(resp, dict) else str(resp)
            response_summaries.append(f"--- {agent_name} ---\n{content}")

        responses_text = "\n\n".join(response_summaries)

        messages = [
            SystemMessage(content=REVIEWER_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"User message: {user_message}\n\n"
                    f"Agent responses:\n{responses_text}\n\n"
                    "Evaluate the above."
                )
            ),
        ]

        response = await self.invoke_llm(messages, use_reasoning=True)
        raw = response.content.strip()

        if raw.startswith("```"):
            raw = raw.split("\n", 1)[1] if "\n" in raw else raw[3:]
        if raw.endswith("```"):
            raw = raw[:-3]
        raw = raw.strip()

        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("Reviewer JSON parse failed; auto-approving")
            data = {"approved": True, "confidence": 0.5, "issues": ["Could not parse reviewer output"], "suggestions": [], "requires_escalation": False}

        review = ReviewResult(
            approved=data.get("approved", True),
            confidence=data.get("confidence", 0.5),
            issues=data.get("issues", []),
            suggestions=data.get("suggestions", []),
            requires_escalation=data.get("requires_escalation", False),
            escalation_reason=data.get("escalation_reason"),
        )

        state.setdefault("review_results", []).append(review.dict())

        if review.requires_escalation:
            state["escalation_requested"] = True
            state["escalation_reason"] = review.escalation_reason or "Reviewer flagged issues"
            state["human_review_required"] = True

        if not review.approved:
            retry_count = state.get("retry_count", 0)
            if retry_count < state.get("max_retries", 3):
                state["retry_count"] = retry_count + 1
                state["status"] = Status.RETRYING.value
                logger.info("Reviewer rejected – scheduling retry %d", retry_count + 1)
            else:
                state["escalation_requested"] = True
                state["escalation_reason"] = "Repeated reviewer rejections"
                state["human_review_required"] = True
                logger.info("Reviewer rejected – max retries reached, escalating")

        logger.info("Reviewer: approved=%s  issues=%d  escalate=%s", review.approved, len(review.issues), review.requires_escalation)
        return state
