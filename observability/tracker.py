"""
Observability tracker – Langfuse, LangSmith, cost-aware model routing.
"""

import os
import time
import logging
from typing import Any, Dict, List, Optional
from datetime import datetime
from collections import defaultdict

from core.config import settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Per-model cost table (USD per 1 000 tokens, approximate Gemini pricing)
# ---------------------------------------------------------------------------
MODEL_COSTS: Dict[str, Dict[str, float]] = {
    "gemini-1.5-flash": {"input": 0.000075, "output": 0.0003},
    "gemini-1.5-pro":   {"input": 0.00125,  "output": 0.005},
    "gemini-2.0-flash":  {"input": 0.0001,   "output": 0.0004},
}


class CostTracker:
    """Track token usage and estimated cost per model / agent."""

    def __init__(self) -> None:
        # {model: {"input_tokens": int, "output_tokens": int, "calls": int}}
        self._usage: Dict[str, Dict[str, int]] = defaultdict(lambda: {"input_tokens": 0, "output_tokens": 0, "calls": 0})
        # {agent: {"latency": [float], "calls": int, "tokens": int}}
        self._agent_stats: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"latency": [], "calls": 0, "tokens": 0})

    def record_call(
        self,
        model: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        agent: Optional[str] = None,
        latency: float = 0.0,
    ) -> None:
        self._usage[model]["input_tokens"] += input_tokens
        self._usage[model]["output_tokens"] += output_tokens
        self._usage[model]["calls"] += 1
        if agent:
            self._agent_stats[agent]["latency"].append(latency)
            self._agent_stats[agent]["calls"] += 1
            self._agent_stats[agent]["tokens"] += input_tokens + output_tokens

    def estimated_cost(self, model: Optional[str] = None) -> float:
        """Return estimated USD cost, optionally filtered by model."""
        total = 0.0
        for m, usage in self._usage.items():
            if model and m != model:
                continue
            rates = MODEL_COSTS.get(m, {"input": 0.0005, "output": 0.002})
            total += usage["input_tokens"] / 1000 * rates["input"]
            total += usage["output_tokens"] / 1000 * rates["output"]
        return round(total, 6)

    def summary(self) -> Dict[str, Any]:
        model_summary = {}
        for m, usage in self._usage.items():
            rates = MODEL_COSTS.get(m, {"input": 0.0005, "output": 0.002})
            cost = (usage["input_tokens"] / 1000 * rates["input"]) + (usage["output_tokens"] / 1000 * rates["output"])
            model_summary[m] = {**usage, "estimated_cost_usd": round(cost, 6)}
        agent_summary = {}
        for a, stats in self._agent_stats.items():
            lats = stats["latency"]
            agent_summary[a] = {
                "calls": stats["calls"],
                "tokens": stats["tokens"],
                "avg_latency": round(sum(lats) / max(len(lats), 1), 3),
                "p95_latency": round(sorted(lats)[int(len(lats) * 0.95)] if lats else 0, 3),
            }
        return {
            "models": model_summary,
            "agents": agent_summary,
            "total_estimated_cost_usd": self.estimated_cost(),
        }

    def reset(self) -> None:
        self._usage.clear()
        self._agent_stats.clear()


class ObservabilityTracker:
    """Unified observability: Langfuse traces, LangSmith callbacks, local logs."""

    def __init__(self) -> None:
        self.cost_tracker = CostTracker()
        self._langfuse_client = None
        self._traces: List[Dict[str, Any]] = []
        self._setup_langfuse()
        self._setup_langsmith()

    # ------------------------------------------------------------------
    # Langfuse
    # ------------------------------------------------------------------
    def _setup_langfuse(self) -> None:
        if not settings.langfuse_enabled:
            logger.info("Langfuse not configured – skipping.")
            return
        try:
            from langfuse import Langfuse
            self._langfuse_client = Langfuse(
                secret_key=settings.langfuse_secret_key,
                public_key=settings.langfuse_public_key,
                host=settings.langfuse_host,
            )
            logger.info("Langfuse client initialised.")
        except Exception as exc:
            logger.warning("Langfuse init failed: %s", exc)

    # ------------------------------------------------------------------
    # LangSmith
    # ------------------------------------------------------------------
    def _setup_langsmith(self) -> None:
        if not settings.langsmith_enabled:
            logger.info("LangSmith not configured – skipping.")
            return
        os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
        os.environ.setdefault("LANGCHAIN_API_KEY", settings.langsmith_api_key or "")
        os.environ.setdefault("LANGCHAIN_PROJECT", settings.langsmith_project)
        os.environ.setdefault("LANGCHAIN_ENDPOINT", "https://api.smith.langchain.com")
        logger.info("LangSmith env vars configured for project '%s'.", settings.langsmith_project)

    # ------------------------------------------------------------------
    # Trace helpers
    # ------------------------------------------------------------------
    def start_trace(self, name: str, metadata: Optional[Dict[str, Any]] = None) -> str:
        trace_id = f"trace_{int(time.time() * 1000)}"
        entry = {
            "trace_id": trace_id,
            "name": name,
            "start_time": datetime.now().isoformat(),
            "end_time": None,
            "metadata": metadata or {},
            "spans": [],
        }
        self._traces.append(entry)

        if self._langfuse_client:
            try:
                self._langfuse_client.trace(id=trace_id, name=name, metadata=metadata or {})
            except Exception as exc:
                logger.debug("Langfuse trace error: %s", exc)

        return trace_id

    def end_trace(self, trace_id: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        for t in self._traces:
            if t["trace_id"] == trace_id:
                t["end_time"] = datetime.now().isoformat()
                if metadata:
                    t["metadata"].update(metadata)
                break

    def add_span(self, trace_id: str, name: str, data: Optional[Dict[str, Any]] = None) -> None:
        for t in self._traces:
            if t["trace_id"] == trace_id:
                t["spans"].append({"name": name, "timestamp": datetime.now().isoformat(), "data": data or {}})
                break

        if self._langfuse_client:
            try:
                self._langfuse_client.span(trace_id=trace_id, name=name, metadata=data or {})
            except Exception:
                pass

    def record_llm_call(
        self,
        model: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        agent: Optional[str] = None,
        latency: float = 0.0,
        trace_id: Optional[str] = None,
    ) -> None:
        self.cost_tracker.record_call(model, input_tokens, output_tokens, agent, latency)
        if trace_id:
            self.add_span(trace_id, f"llm_call:{model}", {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "latency": latency,
                "agent": agent,
            })

    def get_traces(self) -> List[Dict[str, Any]]:
        return list(self._traces)

    def get_cost_summary(self) -> Dict[str, Any]:
        return self.cost_tracker.summary()

    def flush(self) -> None:
        if self._langfuse_client:
            try:
                self._langfuse_client.flush()
            except Exception:
                pass

    def shutdown(self) -> None:
        self.flush()
        if self._langfuse_client:
            try:
                self._langfuse_client.shutdown()
            except Exception:
                pass
