"""
Tech Support Agent – RAG-based documentation lookup, ticket management.
"""

import json
import logging
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from core.config import settings
from core.state import AgentType, Status
from rag.rag_pipeline import RAGPipeline
from tools.tech_support_tools import TechSupportTools
from agents.base_agent import BaseAgent

logger = logging.getLogger(__name__)

TECH_SUPPORT_SYSTEM_PROMPT = """\
You are the Tech Support Agent in a customer-support system.
You have access to these tools ONLY:

Available tools:
- create_support_ticket: Create a ticket. Params: {"user_id": "user001", "subject": "...", "description": "...", "priority": "low|medium|high|critical"}
- get_support_ticket: Get ticket info. Params: {"ticket_id": "TKT001"}
- get_user_tickets: List user tickets. Params: {"user_id": "user001"}
- update_ticket: Update a ticket. Params: {"ticket_id": "TKT001", "status": "open|in_progress|resolved|closed", "notes": "..."}
- search_knowledge_base: Search docs. Params: {"query": "search terms", "category": "optional"}
- get_product_version: Get version info. Params: {"product": "product_name"}

You also have a RAG knowledge base of product documentation that is automatically searched.

Rules:
1. ALWAYS ground your answers in retrieved documentation.
2. Cite sources with [Source: <section_title>].
3. If the knowledge base does not contain an answer, say so explicitly.
4. Never hallucinate solutions that are not in the docs.
5. If the issue is complex, create a support ticket.
6. If the user reports a critical/blocking issue, set requires_escalation = true.

When you want to use a tool respond with JSON:
{
  "action": "<tool_name>",
  "parameters": { ... }
}

For a final answer respond with:
{
  "action": "final_answer",
  "content": "<grounded answer>",
  "confidence": <0-1>,
  "citations": ["<source>", ...],
  "tool_calls_made": ["<tool>", ...],
  "requires_escalation": <bool>,
  "escalation_reason": null or "<reason>"
}
"""


class TechSupportAgent(BaseAgent):
    """Handles technical questions using RAG + support tools."""

    def __init__(self, rag_pipeline: Optional[RAGPipeline] = None) -> None:
        super().__init__(agent_type=AgentType.TECH_SUPPORT, model_name=settings.default_model)
        self.rag = rag_pipeline or RAGPipeline()
        self.tools = TechSupportTools()

    async def process(self, state: Dict[str, Any]) -> Dict[str, Any]:
        user_message = state.get("current_message", "")
        user_id = state.get("user_id", "user001")

        # ---- 1. Retrieve from RAG ----
        try:
            rag_result = await self.rag.query(user_message, n_results=5)
            rag_context = rag_result.answer
            rag_citations = rag_result.citations
        except Exception as exc:
            logger.warning("RAG query failed: %s", exc)
            rag_context = "No documentation found."
            rag_citations = []

        # ---- 2. Build prompt with RAG context ----
        messages = [
            SystemMessage(content=TECH_SUPPORT_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"User ID: {user_id}\n"
                    f"User message: {user_message}\n\n"
                    f"--- Retrieved Documentation ---\n{rag_context}\n"
                    f"--- Citations ---\n{chr(10).join(rag_citations)}\n\n"
                    "Provide your answer. Use tool calls if needed, "
                    "then a final_answer JSON."
                )
            ),
        ]

        tool_calls_made: List[str] = []
        max_iterations = 4
        final_content = ""
        confidence = 0.0
        citations: List[str] = rag_citations
        requires_escalation = False
        escalation_reason: Optional[str] = None

        for _ in range(max_iterations):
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
                final_content = raw
                confidence = 0.6
                break

            action = data.get("action", "final_answer")

            if action == "final_answer":
                final_content = data.get("content", raw)
                confidence = data.get("confidence", 0.7)
                citations = data.get("citations", citations)
                tool_calls_made = data.get("tool_calls_made", tool_calls_made)
                requires_escalation = data.get("requires_escalation", False)
                escalation_reason = data.get("escalation_reason")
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

            result_str = json.dumps(result.dict(), default=str)
            messages.append(HumanMessage(content=f"Tool result for {action}:\n{result_str}\n\nNow provide a final_answer JSON."))

        agent_resp = self.build_agent_response(
            content=final_content or "I could not find relevant information.",
            confidence=confidence,
            tool_calls_made=tool_calls_made,
            citations=citations,
            status=Status.COMPLETED,
            metadata={"requires_escalation": requires_escalation, "escalation_reason": escalation_reason},
        )

        state.setdefault("agent_responses", {})[self.agent_type.value] = agent_resp.dict()

        if requires_escalation:
            state["escalation_requested"] = True
            state["escalation_reason"] = escalation_reason or "Tech support escalation"

        logger.info("TechSupportAgent done – confidence=%.2f  citations=%d", confidence, len(citations))
        return state
