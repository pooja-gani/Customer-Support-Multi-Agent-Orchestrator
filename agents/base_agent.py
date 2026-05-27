"""
Base agent class for Customer Support Squad
"""

import asyncio
import time
import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from datetime import datetime

from core.config import settings
from core.state import AgentType, AgentResponse, Status

logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    """Base class for all agents in the system"""

    def __init__(self, agent_type: AgentType, model_name: Optional[str] = None):
        self.agent_type = agent_type
        self.model_name = model_name or settings.default_model
        self._llm = None
        self._reasoning_llm = None
        self.call_count = 0
        self.total_tokens = 0
        self.total_latency = 0.0

    @staticmethod
    def _create_llm(model: str, temperature: float = 0.1, max_tokens: int = 2048):
        """Create an LLM instance based on the configured provider."""
        provider = settings.llm_provider.lower()
        if provider == "groq":
            from langchain_groq import ChatGroq
            return ChatGroq(
                model=model,
                api_key=settings.groq_api_key,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        else:
            from langchain_google_genai import ChatGoogleGenerativeAI
            return ChatGoogleGenerativeAI(
                model=model,
                google_api_key=settings.google_api_key,
                temperature=temperature,
                max_output_tokens=max_tokens,
            )

    @property
    def llm(self):
        """Lazy-initialize the default (lightweight) LLM"""
        if self._llm is None:
            self._llm = self._create_llm(self.model_name, temperature=0.1, max_tokens=2048)
        return self._llm

    @property
    def reasoning_llm(self):
        """Lazy-initialize the reasoning (heavier) LLM"""
        if self._reasoning_llm is None:
            self._reasoning_llm = self._create_llm(settings.reasoning_model, temperature=0.2, max_tokens=4096)
        return self._reasoning_llm

    @abstractmethod
    async def process(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Process the current state and return updated state"""
        pass

    async def invoke_llm(
        self,
        messages: List[Any],
        use_reasoning: bool = False,
        temperature: Optional[float] = None,
    ) -> Any:
        """Invoke the LLM with tracking and automatic retry on rate limits."""
        model = self.reasoning_llm if use_reasoning else self.llm
        if temperature is not None:
            model = model.bind(temperature=temperature)

        max_retries = 4
        for attempt in range(max_retries):
            start = time.time()
            try:
                response = await model.ainvoke(messages)
                latency = time.time() - start
                self.call_count += 1
                self.total_latency += latency

                usage = getattr(response, "usage_metadata", None)
                if usage:
                    tokens = getattr(usage, "total_tokens", 0) or 0
                    self.total_tokens += tokens

                logger.info(
                    "Agent %s LLM call #%d  latency=%.2fs",
                    self.agent_type.value,
                    self.call_count,
                    latency,
                )
                return response
            except Exception as exc:
                if "429" in str(exc) and attempt < max_retries - 1:
                    wait = 2 ** (attempt + 1)  # 2, 4, 8 seconds
                    logger.warning("Agent %s rate-limited, retrying in %ds…", self.agent_type.value, wait)
                    await asyncio.sleep(wait)
                    continue
                logger.error("Agent %s LLM error: %s", self.agent_type.value, exc)
                raise

    def build_agent_response(
        self,
        content: str,
        confidence: float = 0.8,
        tool_calls_made: Optional[List[str]] = None,
        citations: Optional[List[str]] = None,
        status: Status = Status.COMPLETED,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> AgentResponse:
        """Helper to build a standardised AgentResponse"""
        return AgentResponse(
            agent_type=self.agent_type,
            content=content,
            confidence=min(max(confidence, 0.0), 1.0),
            tool_calls_made=tool_calls_made or [],
            citations=citations or [],
            status=status,
            metadata=metadata or {},
        )

    def get_stats(self) -> Dict[str, Any]:
        """Return performance stats for this agent"""
        avg_latency = self.total_latency / max(self.call_count, 1)
        return {
            "agent_type": self.agent_type.value,
            "call_count": self.call_count,
            "total_tokens": self.total_tokens,
            "total_latency": round(self.total_latency, 3),
            "avg_latency": round(avg_latency, 3),
        }

    def reset_stats(self) -> None:
        self.call_count = 0
        self.total_tokens = 0
        self.total_latency = 0.0
