"""
LangGraph graph – supervisor-based multi-agent customer support.

Graph topology:
  START → guardrails → supervisor → router
                                      ├─ billing_agent ─┐
                                      ├─ tech_support   ─┤→ aggregator → reviewer → review_router
                                      ├─ account_agent  ─┘                             ├─ END (approved)
                                      └─ escalation ──────────────────────────────────→ END
                                                                       retry ──────→ router
                                                                       escalate ──→ escalation → END
"""

import asyncio
import logging
import time
import uuid
from typing import Any, Dict, List, Optional, Annotated
from typing_extensions import TypedDict
from datetime import datetime
import operator

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from agents.supervisor import SupervisorAgent
from agents.billing_agent import BillingAgent
from agents.tech_support_agent import TechSupportAgent
from agents.account_agent import AccountAgent
from agents.reviewer_agent import ReviewerAgent
from agents.escalation_agent import EscalationAgent
from configs.guardrails import run_all_safety_checks
from memory.memory_manager import MemoryManager
from observability.tracker import ObservabilityTracker
from core.state import Status

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# State schema – TypedDict so LangGraph knows the key types
# ---------------------------------------------------------------------------

class GraphState(TypedDict, total=False):
    user_id: str
    conversation_id: str
    current_message: str
    messages: list
    intents: list
    primary_intent: Optional[dict]
    requires_parallel_execution: bool
    agent_responses: dict
    review_results: Annotated[list, operator.add]
    escalation_requested: bool
    escalation_reason: Optional[str]
    human_review_required: bool
    status: str
    errors: Annotated[list, operator.add]
    retry_count: int
    max_retries: int
    safety_checks_passed: bool
    pii_detected: bool
    metadata: dict
    performance_metrics: dict
    start_time: str
    end_time: Optional[str]
    clarification_questions: list
    _trace_id: str

# ---------------------------------------------------------------------------
# Instantiate singletons shared across the graph
# ---------------------------------------------------------------------------
_supervisor = SupervisorAgent()
_billing = BillingAgent()
_tech_support = TechSupportAgent()
_account = AccountAgent()
_reviewer = ReviewerAgent()
_escalation = EscalationAgent()
_memory = MemoryManager()
_obs = ObservabilityTracker()


# ===================================================================
# NODE FUNCTIONS
# ===================================================================

async def guardrails_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """Run safety checks on user input before anything else."""
    text = state.get("current_message", "")
    checks = run_all_safety_checks(text)

    state["safety_checks_passed"] = checks["safe"]
    state["pii_detected"] = checks["has_pii"]
    state.setdefault("metadata", {})["safety"] = checks

    if checks["has_pii"]:
        state["current_message"] = checks["masked_text"]
        logger.info("PII masked in user message")

    if not checks["safe"]:
        state["escalation_requested"] = True
        state["escalation_reason"] = "Prompt-injection / safety violation detected"
        state["human_review_required"] = True
        logger.warning("Safety check FAILED: %s", checks["injection_flags"])

    return state


async def supervisor_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """Intent classification and routing."""
    trace_id = _obs.start_trace("supervisor", {"user_id": state.get("user_id")})
    state["_trace_id"] = trace_id
    start = time.time()

    state = await _supervisor.process(state)

    _obs.record_llm_call(
        model=_supervisor.model_name,
        agent="supervisor",
        latency=time.time() - start,
        trace_id=trace_id,
    )
    return state


async def billing_node(state: Dict[str, Any]) -> Dict[str, Any]:
    start = time.time()
    state = await _billing.process(state)
    _obs.record_llm_call(model=_billing.model_name, agent="billing", latency=time.time() - start, trace_id=state.get("_trace_id"))
    return state


async def tech_support_node(state: Dict[str, Any]) -> Dict[str, Any]:
    start = time.time()
    state = await _tech_support.process(state)
    _obs.record_llm_call(model=_tech_support.model_name, agent="tech_support", latency=time.time() - start, trace_id=state.get("_trace_id"))
    return state


async def account_node(state: Dict[str, Any]) -> Dict[str, Any]:
    start = time.time()
    state = await _account.process(state)
    _obs.record_llm_call(model=_account.model_name, agent="account", latency=time.time() - start, trace_id=state.get("_trace_id"))
    return state


async def parallel_billing_account_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """Execute billing + account agents concurrently."""
    start = time.time()

    billing_state, account_state = await asyncio.gather(
        _billing.process(dict(state)),
        _account.process(dict(state)),
    )

    # Merge agent_responses from both
    merged = state.copy()
    merged.setdefault("agent_responses", {})
    for s in (billing_state, account_state):
        for k, v in s.get("agent_responses", {}).items():
            merged["agent_responses"][k] = v
        if s.get("escalation_requested"):
            merged["escalation_requested"] = True
            merged["escalation_reason"] = s.get("escalation_reason", merged.get("escalation_reason"))

    elapsed = time.time() - start
    merged.setdefault("performance_metrics", {})["parallel_latency"] = round(elapsed, 3)
    logger.info("Parallel billing+account done in %.2fs", elapsed)
    return merged


async def parallel_billing_tech_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """Execute billing + tech support agents concurrently."""
    start = time.time()

    billing_state, tech_state = await asyncio.gather(
        _billing.process(dict(state)),
        _tech_support.process(dict(state)),
    )

    merged = state.copy()
    merged.setdefault("agent_responses", {})
    for s in (billing_state, tech_state):
        for k, v in s.get("agent_responses", {}).items():
            merged["agent_responses"][k] = v
        if s.get("escalation_requested"):
            merged["escalation_requested"] = True
            merged["escalation_reason"] = s.get("escalation_reason", merged.get("escalation_reason"))

    elapsed = time.time() - start
    merged.setdefault("performance_metrics", {})["parallel_latency"] = round(elapsed, 3)
    logger.info("Parallel billing+tech done in %.2fs", elapsed)
    return merged


async def parallel_all_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """Execute billing + tech + account agents concurrently."""
    start = time.time()

    billing_state, tech_state, account_state = await asyncio.gather(
        _billing.process(dict(state)),
        _tech_support.process(dict(state)),
        _account.process(dict(state)),
    )

    merged = state.copy()
    merged.setdefault("agent_responses", {})
    for s in (billing_state, tech_state, account_state):
        for k, v in s.get("agent_responses", {}).items():
            merged["agent_responses"][k] = v
        if s.get("escalation_requested"):
            merged["escalation_requested"] = True
            merged["escalation_reason"] = s.get("escalation_reason", merged.get("escalation_reason"))

    elapsed = time.time() - start
    merged.setdefault("performance_metrics", {})["parallel_latency"] = round(elapsed, 3)
    logger.info("Parallel all agents done in %.2fs", elapsed)
    return merged


async def reviewer_node(state: Dict[str, Any]) -> Dict[str, Any]:
    start = time.time()
    state = await _reviewer.process(state)
    _obs.record_llm_call(model=_reviewer.model_name, agent="reviewer", latency=time.time() - start, trace_id=state.get("_trace_id"))
    return state


async def escalation_node(state: Dict[str, Any]) -> Dict[str, Any]:
    state = await _escalation.process(state)
    _obs.end_trace(state.get("_trace_id", ""), {"status": "escalated"})
    return state


async def finalize_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """Mark conversation complete and persist memory."""
    state["status"] = Status.COMPLETED.value
    state["end_time"] = datetime.now().isoformat()
    _obs.end_trace(state.get("_trace_id", ""), {"status": "completed"})
    _obs.flush()
    return state


# ===================================================================
# ROUTING FUNCTIONS
# ===================================================================

def safety_router(state: Dict[str, Any]) -> str:
    """After guardrails: escalate or continue to supervisor."""
    if not state.get("safety_checks_passed", True):
        return "escalation"
    return "supervisor"


def intent_router(state: Dict[str, Any]) -> str:
    """After supervisor: route to the correct worker(s)."""
    if state.get("escalation_requested"):
        return "escalation"

    intents = state.get("intents", [])
    if not intents:
        return "escalation"

    primary = intents[0].get("type", "general") if intents else "general"
    parallel = state.get("requires_parallel_execution", False)

    # Collect unique intent types
    types = list({i.get("type", "general") for i in intents})

    if parallel and len(types) > 1:
        has_billing = "billing" in types
        has_tech = "tech_support" in types
        has_account = "account" in types
        if has_billing and has_account and not has_tech:
            return "parallel_billing_account"
        if has_billing and has_tech and not has_account:
            return "parallel_billing_tech"
        if len(types) >= 3:
            return "parallel_all"
        # fallback: pick first
        return _single_route(primary)

    return _single_route(primary)


def _single_route(intent: str) -> str:
    mapping = {
        "billing": "billing",
        "tech_support": "tech_support",
        "account": "account",
        "general": "tech_support",
        "malicious": "escalation",
        "escalation": "escalation",
    }
    return mapping.get(intent, "tech_support")


def review_router(state: Dict[str, Any]) -> str:
    """After reviewer: finalize, retry, or escalate."""
    if state.get("escalation_requested") or state.get("human_review_required"):
        return "escalation"

    reviews = state.get("review_results", [])
    if reviews:
        last = reviews[-1] if isinstance(reviews[-1], dict) else reviews[-1].dict()
        if not last.get("approved", True):
            if state.get("status") == Status.RETRYING.value:
                return "router"  # retry the worker
            return "escalation"

    return "finalize"


# ===================================================================
# BUILD GRAPH
# ===================================================================

def build_support_graph() -> StateGraph:
    """Construct and compile the LangGraph StateGraph."""

    graph = StateGraph(GraphState)

    # --- Add nodes ---
    graph.add_node("guardrails", guardrails_node)
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("billing", billing_node)
    graph.add_node("tech_support", tech_support_node)
    graph.add_node("account", account_node)
    graph.add_node("parallel_billing_account", parallel_billing_account_node)
    graph.add_node("parallel_billing_tech", parallel_billing_tech_node)
    graph.add_node("parallel_all", parallel_all_node)
    graph.add_node("reviewer", reviewer_node)
    graph.add_node("escalation", escalation_node)
    graph.add_node("finalize", finalize_node)

    # --- Entry ---
    graph.set_entry_point("guardrails")

    # --- Edges ---
    graph.add_conditional_edges("guardrails", safety_router, {
        "supervisor": "supervisor",
        "escalation": "escalation",
    })

    graph.add_conditional_edges("supervisor", intent_router, {
        "billing": "billing",
        "tech_support": "tech_support",
        "account": "account",
        "parallel_billing_account": "parallel_billing_account",
        "parallel_billing_tech": "parallel_billing_tech",
        "parallel_all": "parallel_all",
        "escalation": "escalation",
    })

    # After each worker → reviewer
    for worker in ("billing", "tech_support", "account",
                    "parallel_billing_account", "parallel_billing_tech", "parallel_all"):
        graph.add_edge(worker, "reviewer")

    # Reviewer routing
    graph.add_conditional_edges("reviewer", review_router, {
        "finalize": "finalize",
        "router": "supervisor",   # retry goes through supervisor again
        "escalation": "escalation",
    })

    # Terminal nodes
    graph.add_edge("escalation", END)
    graph.add_edge("finalize", END)

    return graph


def compile_graph(checkpointer=None):
    """Compile the graph with optional checkpointer."""
    graph = build_support_graph()
    checkpointer = checkpointer or MemorySaver()
    return graph.compile(checkpointer=checkpointer)


# ===================================================================
# CONVENIENCE RUNNER
# ===================================================================

async def run_conversation(
    user_message: str,
    user_id: str = "user001",
    conversation_id: Optional[str] = None,
    compiled_graph=None,
) -> Dict[str, Any]:
    """High-level helper to run a single user message through the graph."""

    conversation_id = conversation_id or f"conv_{uuid.uuid4().hex[:12]}"

    initial_state: Dict[str, Any] = {
        "user_id": user_id,
        "conversation_id": conversation_id,
        "current_message": user_message,
        "messages": [{"content": user_message, "role": "user", "timestamp": datetime.now().isoformat()}],
        "intents": [],
        "primary_intent": None,
        "requires_parallel_execution": False,
        "agent_responses": {},
        "review_results": [],
        "escalation_requested": False,
        "escalation_reason": None,
        "human_review_required": False,
        "status": Status.PENDING.value,
        "errors": [],
        "retry_count": 0,
        "max_retries": 3,
        "safety_checks_passed": True,
        "pii_detected": False,
        "metadata": {},
        "performance_metrics": {},
        "start_time": datetime.now().isoformat(),
    }

    graph = compiled_graph or compile_graph()
    config = {"configurable": {"thread_id": conversation_id}}

    final_state = await graph.ainvoke(initial_state, config=config)
    return final_state
