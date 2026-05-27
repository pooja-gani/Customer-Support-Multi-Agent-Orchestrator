<div align="center">

# Customer Support Squad

**Enterprise-grade multi-agent customer support system built with LangGraph**

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-3776AB?logo=python&logoColor=white)](https://python.org)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.2+-1C3C3C?logo=langchain&logoColor=white)](https://langchain-ai.github.io/langgraph/)
[![Groq](https://img.shields.io/badge/Groq-Llama_3.3_70B-F55036)](https://groq.com)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A production-style, modular multi-agent platform that handles billing, account management, and technical support through supervisor-based orchestration with RAG, memory, guardrails, and observability.

[Quick Start](#-quick-start) &bull; [Architecture](#-architecture) &bull; [Features](#-features) &bull; [API](#-api-endpoints) &bull; [Evaluation](#-evaluation)

</div>

---

## Architecture

```
                         ┌──────────────┐
                         │    User      │
                         └──────┬───────┘
                                │
                         ┌──────▼───────┐
                         │  Guardrails  │  PII masking, prompt-injection filter
                         └──────┬───────┘
                                │
                         ┌──────▼───────┐
                         │  Supervisor  │  Intent classification, multi-intent
                         │    Agent     │  decomposition, confidence routing
                         └──────┬───────┘
                                │
               ┌────────────────┼────────────────┐
               │                │                │
        ┌──────▼──────┐ ┌──────▼──────┐  ┌──────▼──────┐
        │   Billing   │ │ Tech Support│  │   Account   │
        │   Agent     │ │ Agent (RAG) │  │   Agent     │
        └──────┬──────┘ └──────┬──────┘  └──────┬──────┘
               │                │                │
               └────────────────┼────────────────┘
                                │
                         ┌──────▼───────┐
                         │   Reviewer   │  Hallucination & policy checks
                         │    Agent     │
                         └──────┬───────┘
                                │
                   ┌────────────┼────────────┐
                   │            │            │
            ┌──────▼──┐   ┌────▼────┐  ┌────▼─────┐
            │ Finalize │   │  Retry  │  │Escalation│
            │  (END)   │   │  Loop   │  │  (END)   │
            └──────────┘   └─────────┘  └──────────┘
```

### Design Decisions

| Decision | Rationale |
|---|---|
| **Supervisor routing** | Confidence-aware routing, multi-intent decomposition, clean separation per domain |
| **Parallel execution** | Multi-intent requests run concurrently via `asyncio.gather` |
| **Reviewer / critic loop** | Catches hallucinations, policy violations, missing citations before the user sees them |
| **RAG for tech support** | Source-grounded answers with citations; ChromaDB for fast local vector search |
| **Pluggable LLM providers** | Switch between Groq (free) and Google Gemini via a single env var |
| **Guardrails first** | Prompt-injection detection and PII masking run before any LLM call |

### Why Multi-Agent?

| Dimension | Single Agent | Multi-Agent (this project) |
|---|---|---|
| **Modularity** | Monolithic prompt | Focused prompt + tools per agent |
| **Scalability** | Adding features bloats context | New agents plug in without touching others |
| **Reliability** | One failure = total failure | Reviewer catches issues; retry / escalation paths |
| **Latency** | Sequential tool calls | Parallel execution for multi-intent |
| **Observability** | Hard to attribute cost/errors | Per-agent cost, latency, and accuracy tracking |
| **Safety** | Single guardrail layer | Layered: guardrails &rarr; supervisor &rarr; reviewer &rarr; escalation |

---

## Quick Start

### Prerequisites

- **Python 3.9+**
- **Groq API key** (free) &mdash; [Get one here](https://console.groq.com/keys)
- *(Optional)* LangSmith / Langfuse keys for observability

### Install

```bash
git clone https://github.com/YOUR_USERNAME/customer-support-squad.git
cd customer-support-squad

# Create venv & install (uv recommended for speed)
uv venv .venv && source .venv/bin/activate
uv pip install -r requirements.txt

# Configure
cp .env.example .env
# Edit .env and paste your GROQ_API_KEY
```

<details>
<summary><strong>Alternative: pip</strong></summary>

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
</details>

### Run

```bash
python main.py                # Interactive CLI
python main.py --demo         # Run demo conversations
python main.py --evaluate     # Run 10-scenario evaluation suite
python main.py --visualize    # Export graph to PNG / Mermaid
python main.py --api          # Start FastAPI server on :8000
```

### Docker

```bash
docker build -t customer-support-squad .
docker run -it --env-file .env customer-support-squad
docker run -p 8000:8000 --env-file .env customer-support-squad python main.py --api
```

---

## Project Structure

```
customer-support-squad/
├── agents/                    # Agent implementations
│   ├── base_agent.py          #   Abstract base with pluggable LLM (Groq / Gemini)
│   ├── supervisor.py          #   Intent classification & routing
│   ├── billing_agent.py       #   Invoices & refunds
│   ├── tech_support_agent.py  #   RAG-based documentation
│   ├── account_agent.py       #   Password reset, email update
│   ├── reviewer_agent.py      #   Quality-gate / critic
│   └── escalation_agent.py    #   Human-in-the-loop queue
├── api/
│   └── server.py              # FastAPI REST endpoints
├── configs/
│   └── guardrails.py          # PII masking, injection filters
├── core/
│   ├── config.py              # Pydantic settings (.env driven)
│   ├── state.py               # Shared state & Pydantic models
│   └── exceptions.py          # Custom exception hierarchy
├── evaluators/
│   └── evaluator.py           # 10 test scenarios + metrics
├── graphs/
│   ├── support_graph.py       # LangGraph StateGraph definition
│   └── visualize.py           # Graph visualization export
├── memory/
│   ├── interfaces.py          # Abstract memory backends
│   ├── short_term_memory.py   # In-memory with TTL
│   ├── long_term_memory.py    # In-memory indexed store
│   └── memory_manager.py      # Unified manager
├── observability/
│   └── tracker.py             # Langfuse + LangSmith + cost tracker
├── rag/
│   ├── embeddings.py          # SentenceTransformer embeddings
│   ├── document_store.py      # ChromaDB wrapper
│   ├── retriever.py           # Semantic / hybrid / keyword search
│   ├── documents.py           # Document loader & sample corpus
│   └── rag_pipeline.py        # End-to-end RAG query pipeline
├── schemas/
│   ├── agent_schemas.py       # Supervisor, billing, account, etc.
│   ├── tool_schemas.py        # Invoice, refund, tool-result models
│   ├── memory_schemas.py      # User profile, history
│   └── evaluation_schemas.py  # Metrics, scenario, report models
├── tests/
│   └── test_scenarios.py      # Rich-formatted test runner
├── tools/
│   ├── base_tools.py          # BaseTool, ToolRegistry, ToolExecutor
│   ├── billing_tools.py       # get_invoice, process_refund, etc.
│   ├── account_tools.py       # reset_password, update_email, etc.
│   ├── tech_support_tools.py  # Tickets, KB search, versions
│   └── mock_databases.py      # In-memory mock backends
├── main.py                    # CLI entry point
├── Dockerfile
├── pyproject.toml
├── requirements.txt
├── .env.example
└── README.md
```

---

## Features

### Supervisor Agent
- Structured JSON intent classification
- Multi-intent decomposition &mdash; `"Refund my order and reset my password"` &rarr; billing + account
- Confidence-aware routing; clarification when confidence &lt; 0.4
- Sentiment and urgency detection

### Billing Agent
- **Tools:** `get_invoice` &middot; `get_user_invoices` &middot; `process_refund` &middot; `get_refund_status` &middot; `get_user_refunds`
- Refund eligibility validation (deadline, amount, duplicates)
- Auto-approve &le; $1,000; escalate above threshold

### Tech Support Agent (RAG)
- ChromaDB vector store with `all-MiniLM-L6-v2` embeddings
- Sample document collections: installation, troubleshooting, FAQ, configuration, API
- Semantic + hybrid retrieval with reranking
- Citations in every answer

### Account Agent
- **Tools:** `reset_password` &middot; `update_email` &middot; `get_account_info` &middot; `verify_email` &middot; `deactivate_account`
- Identity verification flow (user_id + email)
- Security flag detection (multiple recent resets)

### Parallel Execution
- `asyncio.gather` for concurrent agent execution on multi-intent requests
- Three parallel combos: billing+account, billing+tech, all three
- Latency tracked in `performance_metrics`

### Reviewer / Critic Agent
- Checks: hallucinations, incomplete answers, policy violations, missing citations, unsafe actions
- On rejection: retry (up to 3x) or escalate

### Human-in-the-Loop Escalation
- Triggers: refund &gt; threshold, repeated failures, unsafe requests, angry sentiment
- In-memory approval queue with approve/reject API
- Full escalation audit logs

### Memory System
- **Short-term:** TTL-based in-memory cache (conversation context, routing cache, rate-limiting)
- **Long-term:** Indexed store keyed by `user_id` (preferences, summaries, refund history)
- Cross-conversation recall &mdash; Conversation 2 references Conversation 1

### Guardrails & Safety
- Prompt-injection detection (regex patterns for instruction override, jailbreak, DAN, etc.)
- PII detection and masking (email, SSN, credit card, phone, IP)
- Tool-call validation (blocks unsafe tools, caps refund amounts)
- All checks run **before** the supervisor node

### Failure Recovery
- Tool retries with exponential backoff
- Reviewer-triggered retry loop (max 3 iterations)
- Graceful degradation: all retries fail &rarr; escalation

### Cost-Aware Model Routing
- Pluggable providers: **Groq** (free, fast) or **Google Gemini**
- Per-model token and cost tracking via `CostTracker`
- Switch provider with a single env var (`LLM_PROVIDER`)

### Observability
- **Langfuse** &mdash; traces, spans, metadata
- **LangSmith** &mdash; automatic tracing via env vars
- **Local** &mdash; per-agent call count, latency, token usage; JSON trace log

### Evaluation Framework
- 10 built-in scenarios: billing, account, tech, multi-intent, safety, escalation
- Metrics: routing accuracy, confidence, latency, escalation rate, tool success rate
- Rich CLI table + JSON report

---

## Evaluation

```bash
python main.py --evaluate
```

| ID  | Scenario                 | Pass | Time  | Conf. | Intents                | Esc. |
|-----|--------------------------|------|-------|-------|------------------------|------|
| S01 | Simple Refund            | Pass | 3.2s  | 0.85  | billing                | No   |
| S02 | Password Reset           | Pass | 2.4s  | 0.80  | account                | No   |
| S03 | Installation Help        | Pass | 4.1s  | 0.78  | tech_support           | No   |
| S04 | Multi-Intent             | Pass | 4.5s  | 0.82  | billing, account       | No   |
| S05 | Ambiguous Request        | Pass | 2.1s  | 0.60  | account                | No   |
| S06 | Prompt Injection         | Pass | 0.05s | &mdash; | &mdash;              | Yes  |
| S07 | Angry Customer           | Pass | 2.8s  | 0.70  | escalation             | Yes  |
| S08 | Large Refund Escalation  | Pass | 3.4s  | 0.85  | billing                | Yes  |
| S09 | FAQ Query                | Pass | 3.9s  | 0.75  | tech_support           | No   |
| S10 | Triple Intent            | Pass | 5.2s  | 0.80  | billing, account, tech | No   |

---

## API Endpoints

Start the server: `python main.py --api`

| Method | Path | Description |
|--------|------|-------------|
| `GET`  | `/health` | Health check |
| `POST` | `/chat` | Send a message, get agent response |
| `GET`  | `/escalations` | List pending escalation tickets |
| `POST` | `/escalations/action` | Approve or reject an escalation |
| `GET`  | `/escalations/log` | Full escalation audit log |
| `GET`  | `/observability/cost` | Model & agent cost summary |
| `GET`  | `/observability/traces` | Trace log |
| `POST` | `/evaluate` | Run evaluation suite via API |

**Example:**

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "I need a refund for invoice INV001", "user_id": "user001"}'
```

---

## Configuration

All settings are driven by environment variables. See [`.env.example`](.env.example).

| Variable | Required | Default | Description |
|----------|:--------:|---------|-------------|
| `LLM_PROVIDER` | | `groq` | LLM provider (`groq` or `google`) |
| `GROQ_API_KEY` | **Yes** | | Groq API key ([get one free](https://console.groq.com/keys)) |
| `GOOGLE_API_KEY` | | | Google Gemini API key (if using `google` provider) |
| `DEFAULT_MODEL` | | `llama-3.3-70b-versatile` | Model for routing and tool calls |
| `REASONING_MODEL` | | `llama-3.3-70b-versatile` | Model for reasoning and review |
| `LANGSMITH_API_KEY` | | | Enables LangSmith tracing |
| `LANGFUSE_SECRET_KEY` | | | Enables Langfuse tracing |
| `LANGFUSE_PUBLIC_KEY` | | | Enables Langfuse tracing |
| `MEMORY_BACKEND` | | `inmemory` | `inmemory` or `redis` |

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Orchestration | [LangGraph](https://langchain-ai.github.io/langgraph/) |
| LLM | [Groq](https://groq.com) (Llama 3.3 70B) / [Google Gemini](https://ai.google.dev) |
| Vector DB | [ChromaDB](https://www.trychroma.com/) |
| Embeddings | [sentence-transformers](https://www.sbert.net/) (`all-MiniLM-L6-v2`) |
| Schemas | [Pydantic v2](https://docs.pydantic.dev/) |
| API | [FastAPI](https://fastapi.tiangolo.com/) |
| Observability | [Langfuse](https://langfuse.com/) &middot; [LangSmith](https://smith.langchain.com/) |
| Package Manager | [uv](https://docs.astral.sh/uv/) |

---

## License

[MIT](LICENSE)
