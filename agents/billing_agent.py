"""
Billing Agent – invoice lookup, refund processing, eligibility checks.
"""

import json
import logging
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from core.config import settings
from core.state import AgentType, Status
from tools.billing_tools import BillingTools
from agents.base_agent import BaseAgent

logger = logging.getLogger(__name__)

BILLING_SYSTEM_PROMPT = """\
You are the Billing Agent in a customer-support system.
You have access to these billing tools ONLY:

Available tools:
- get_invoice: Get invoice info. Params: {"invoice_id": "INV001"} or {"user_id": "user001"}
- get_user_invoices: List all invoices for a user. Params: {"user_id": "user001"}
- process_refund: Process a refund. Params: {"invoice_id": "INV001", "amount": 100.0, "reason": "..."}
- get_refund_status: Check refund status. Params: {"refund_id": "REF001"}
- get_user_refunds: List all refunds for a user. Params: {"user_id": "user001"}

Your responsibilities:
1. Look up invoice information when requested.
2. Process refund requests after verifying eligibility.
3. NEVER approve a refund > $1000 without escalation.
4. Report tool results clearly and cite invoice/refund IDs.

When you decide to use a tool respond with ONLY a JSON object:
{
  "action": "<tool_name>",
  "parameters": { ... }
}

When you have a final answer respond with:
{
  "action": "final_answer",
  "content": "<answer to the user>",
  "confidence": <0-1>,
  "tool_calls_made": ["<tool>", ...],
  "requires_escalation": false,
  "escalation_reason": null
}
"""


class BillingAgent(BaseAgent):
    """Handles billing queries, invoices and refunds."""

    def __init__(self) -> None:
        super().__init__(agent_type=AgentType.BILLING, model_name=settings.default_model)
        self.tools = BillingTools()

    async def process(self, state: Dict[str, Any]) -> Dict[str, Any]:
        user_message = state.get("current_message", "")
        user_id = state.get("user_id", "user001")

        messages = [
            SystemMessage(content=BILLING_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"User ID: {user_id}\n"
                    f"User message: {user_message}\n\n"
                    "Decide what action to take."
                )
            ),
        ]

        tool_calls_made: List[str] = []
        max_iterations = 5
        final_content = ""
        confidence = 0.0
        requires_escalation = False
        escalation_reason: Optional[str] = None

        for _ in range(max_iterations):
            response = await self.invoke_llm(messages)
            raw = response.content.strip()

            # Strip markdown fences
            if raw.startswith("```"):
                raw = raw.split("\n", 1)[1] if "\n" in raw else raw[3:]
            if raw.endswith("```"):
                raw = raw[:-3]
            raw = raw.strip()

            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                # Treat as final answer text
                final_content = raw
                confidence = 0.6
                break

            action = data.get("action", "final_answer")

            if action == "final_answer":
                final_content = data.get("content", raw)
                confidence = data.get("confidence", 0.8)
                requires_escalation = data.get("requires_escalation", False)
                escalation_reason = data.get("escalation_reason")
                tool_calls_made = data.get("tool_calls_made", tool_calls_made)
                break

            # Execute tool
            tool = self.tools.get_tool(action)
            if tool is None:
                messages.append(HumanMessage(content=f"Tool '{action}' not found. Try another."))
                continue

            params = data.get("parameters", {})
            if "user_id" not in params:
                params["user_id"] = user_id
            result = await tool.safe_execute(**params)
            tool_calls_made.append(action)

            # Feed result back
            result_str = json.dumps(result.dict(), default=str)
            messages.append(HumanMessage(content=f"Tool result for {action}:\n{result_str}\n\nProvide a final_answer JSON now."))

        # Build agent response and attach to state
        agent_resp = self.build_agent_response(
            content=final_content or "I could not complete the billing request.",
            confidence=confidence,
            tool_calls_made=tool_calls_made,
            status=Status.COMPLETED,
            metadata={"requires_escalation": requires_escalation, "escalation_reason": escalation_reason},
        )

        state.setdefault("agent_responses", {})[self.agent_type.value] = agent_resp.dict()

        if requires_escalation:
            state["escalation_requested"] = True
            state["escalation_reason"] = escalation_reason or "Billing escalation"

        logger.info("BillingAgent done – confidence=%.2f  tools=%s", confidence, tool_calls_made)
        return state
