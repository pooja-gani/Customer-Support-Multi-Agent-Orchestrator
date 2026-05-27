"""
FastAPI server for Customer Support Squad.
"""

import asyncio
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from graphs.support_graph import compile_graph, run_conversation
from agents.escalation_agent import EscalationAgent
from observability.tracker import ObservabilityTracker
from evaluators.evaluator import Evaluator, SCENARIOS

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Customer Support Squad API",
    description="Enterprise multi-agent customer support system",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_graph = compile_graph()
_obs = ObservabilityTracker()

# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=5000)
    user_id: str = Field(default="user001")
    conversation_id: Optional[str] = None

class ChatResponse(BaseModel):
    conversation_id: str
    response: str
    status: str
    intents: List[str]
    escalated: bool
    metadata: Dict[str, Any] = {}

class EscalationAction(BaseModel):
    ticket_id: str
    action: str  # approve / reject
    actor: str
    notes: str = ""

class HealthResponse(BaseModel):
    status: str
    timestamp: str
    version: str = "0.1.0"

# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(status="healthy", timestamp=datetime.now().isoformat())


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    try:
        state = await run_conversation(
            user_message=req.message,
            user_id=req.user_id,
            conversation_id=req.conversation_id,
            compiled_graph=_graph,
        )

        # Build response text
        parts = []
        for resp in state.get("agent_responses", {}).values():
            c = resp.get("content", "") if isinstance(resp, dict) else str(resp)
            if c:
                parts.append(c)
        response_text = "\n\n".join(parts) or "No response generated."

        return ChatResponse(
            conversation_id=state.get("conversation_id", ""),
            response=response_text,
            status=state.get("status", "unknown"),
            intents=[i.get("type", "unknown") for i in state.get("intents", [])],
            escalated=state.get("escalation_requested", False),
            metadata=state.get("metadata", {}),
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/escalations")
async def list_escalations() -> List[Dict[str, Any]]:
    return EscalationAgent.get_escalation_queue()


@app.post("/escalations/action")
async def escalation_action(req: EscalationAction) -> Dict[str, Any]:
    if req.action == "approve":
        ok = EscalationAgent.approve_escalation(req.ticket_id, req.actor, req.notes)
    elif req.action == "reject":
        ok = EscalationAgent.reject_escalation(req.ticket_id, req.actor, req.notes)
    else:
        raise HTTPException(400, "action must be 'approve' or 'reject'")
    if not ok:
        raise HTTPException(404, f"Ticket {req.ticket_id} not found")
    return {"status": "ok", "ticket_id": req.ticket_id, "action": req.action}


@app.get("/escalations/log")
async def escalation_log() -> List[Dict[str, Any]]:
    return EscalationAgent.get_escalation_log()


@app.get("/observability/cost")
async def cost_summary() -> Dict[str, Any]:
    return _obs.get_cost_summary()


@app.get("/observability/traces")
async def traces() -> List[Dict[str, Any]]:
    return _obs.get_traces()


@app.post("/evaluate")
async def run_eval() -> Dict[str, Any]:
    evaluator = Evaluator(SCENARIOS)
    report = await evaluator.run_all()
    return report.dict()
