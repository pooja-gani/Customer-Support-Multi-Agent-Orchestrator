"""
Account Agent – password reset, email update, account info.
"""

import json
import logging
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from core.config import settings
from core.state import AgentType, Status
from tools.account_tools import AccountTools
from agents.base_agent import BaseAgent

logger = logging.getLogger(__name__)

ACCOUNT_SYSTEM_PROMPT = """\
You are the Account Agent in a customer-support system.
You have access to these tools ONLY:

Available tools:
- reset_password: Reset user password. Params: {"user_id": "user001", "email": "user@example.com"}
- update_email: Update user email. Params: {"user_id": "user001", "current_email": "old@example.com", "new_email": "new@example.com"}
- get_account_info: Get account details. Params: {"user_id": "user001"}
- verify_email: Verify email address. Params: {"email": "user@example.com"}
- deactivate_account: Deactivate account. Params: {"user_id": "user001", "reason": "..."}

Rules:
1. ALWAYS verify the user's identity (user_id + email) before changes.
2. For password resets, initiate verification flow.
3. For email updates, require current email confirmation.
4. Never expose full passwords or security answers.
5. Flag suspicious activity (multiple resets in short time).

When using a tool respond with JSON:
{
  "action": "<tool_name>",
  "parameters": { ... }
}

For a final answer:
{
  "action": "final_answer",
  "content": "<answer>",
  "confidence": <0-1>,
  "tool_calls_made": ["<tool>", ...],
  "requires_escalation": <bool>,
  "escalation_reason": null or "<reason>"
}
"""


class AccountAgent(BaseAgent):
    """Handles account operations – resets, email updates, info queries."""

    def __init__(self) -> None:
        super().__init__(agent_type=AgentType.ACCOUNT, model_name=settings.default_model)
        self.tools = AccountTools()

    async def process(self, state: Dict[str, Any]) -> Dict[str, Any]:
        user_message = state.get("current_message", "")
        user_id = state.get("user_id", "user001")

        messages = [
            SystemMessage(content=ACCOUNT_SYSTEM_PROMPT),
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

            if raw.startswith("```"):
                raw = raw.split("\n", 1)[1] if "\n" in raw else raw[3:]
            if raw.endswith("```"):
                raw = raw[:-3]
            raw = raw.strip()

            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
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

            tool = self.tools.get_tool(action)
            if tool is None:
                messages.append(HumanMessage(content=f"Tool '{action}' not found. Try another."))
                continue

            params = data.get("parameters", {})
            if "user_id" not in params:
                params["user_id"] = user_id
            result = await tool.safe_execute(**params)
            tool_calls_made.append(action)

            result_str = json.dumps(result.dict(), default=str)
            messages.append(HumanMessage(content=f"Tool result for {action}:\n{result_str}\n\nProvide a final_answer JSON now."))

        agent_resp = self.build_agent_response(
            content=final_content or "I could not complete the account request.",
            confidence=confidence,
            tool_calls_made=tool_calls_made,
            status=Status.COMPLETED,
            metadata={"requires_escalation": requires_escalation, "escalation_reason": escalation_reason},
        )

        state.setdefault("agent_responses", {})[self.agent_type.value] = agent_resp.dict()

        if requires_escalation:
            state["escalation_requested"] = True
            state["escalation_reason"] = escalation_reason or "Account escalation"

        logger.info("AccountAgent done – confidence=%.2f  tools=%s", confidence, tool_calls_made)
        return state
