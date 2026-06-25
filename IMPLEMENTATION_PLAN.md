# ARIA — Autonomous Research & Intelligence Assistant
## Implementation Plan
`H:\Training\AI_Engineering\ARIA`

---

## What we're building

ARIA is a multi-agent system that accepts a business question and autonomously
researches, computes, writes, and delivers a structured report. It demonstrates
every key agentic engineering capability in one coherent application:

| Capability | How ARIA implements it |
|---|---|
| Multi-agent | 4 LangGraph agents: Orchestrator, Researcher, Analyst, Writer |
| Skills | Typed `skill_registry` per agent; Orchestrator matches tasks to skills |
| Sessions | LangGraph checkpointer (Redis) — survives restarts, resumes mid-task |
| Memories | Redis (short-term) + Qdrant (long-term cross-session) |
| Tool calling | Tavily search, Qdrant retrieval, E2B sandbox, structured output chains |
| Code execution | E2B ephemeral Python sandbox — safe, auditable, result-structured |
| A2A communication | Typed message bus: TaskRequest / TaskResult / ClarificationRequest |

---

## Folder structure

```
ARIA/
├── docker-compose.yml          ← extends AgentGuard stack + adds Redis, Qdrant
├── .env.example
├── CLAUDE.md                   ← project context for Claude Code
├── README.md
│
├── agents/
│   ├── __init__.py
│   ├── orchestrator.py         ← plans DAG, delegates, resolves
│   ├── researcher.py           ← web search + RAG retrieval
│   ├── analyst.py              ← code execution + eval metrics
│   └── writer.py               ← draft → critique → revise loop
│
├── skills/
│   ├── __init__.py
│   ├── registry.py             ← SkillRegistry dataclass + loader
│   ├── researcher_skills.py    ← web_search, rag_retrieve, summarise
│   ├── analyst_skills.py       ← run_python, compute_metrics, chart
│   └── writer_skills.py        ← draft_section, self_critique, format_report
│
├── tools/
│   ├── __init__.py
│   ├── search.py               ← Tavily wrapper
│   ├── rag.py                  ← Qdrant ingestion + retrieval
│   ├── sandbox.py              ← E2B Python execution wrapper
│   └── structured_output.py   ← Pydantic output schemas
│
├── bus/
│   ├── __init__.py
│   ├── messages.py             ← TaskRequest, TaskResult, ClarificationRequest
│   └── broker.py               ← Redis pub/sub broker
│
├── memory/
│   ├── __init__.py
│   ├── session.py              ← LangGraph checkpointer (Redis backend)
│   └── longterm.py             ← Qdrant long-term memory (cross-session)
│
├── guardrails/
│   ├── __init__.py
│   ├── injection.py            ← prompt injection detection
│   └── pii.py                  ← PII masking before LLM calls
│
├── observability/
│   ├── __init__.py
│   └── tracing.py              ← Langfuse span wrappers
│
├── api/
│   ├── __init__.py
│   ├── main.py                 ← FastAPI app
│   └── routes.py               ← /run /status /sessions endpoints
│
├── evals/
│   ├── run_fast_evals.py       ← ROUGE + exact match (every PR)
│   ├── run_full_evals.py       ← DeepEval LLM-as-judge (merge to main)
│   ├── datasets/
│   │   └── qa_pairs.json       ← baseline eval dataset
│   └── baselines/              ← MLflow-logged baseline runs
│
└── tests/
    ├── test_agents.py
    ├── test_tools.py
    └── test_bus.py
```

---

## Phases

### Phase 1 — Skeleton + infrastructure (Days 1–3)

**Goal:** `docker compose up` works; agents can exchange a message end-to-end.

1. **Repo init**
   - `git init`, `.gitignore`, `pyproject.toml` (uv or pip-tools)
   - Copy `.env.example`; fill API keys: `OPENROUTER_API_KEY`, `TAVILY_API_KEY`, `E2B_API_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_PUBLIC_KEY`

2. **`docker-compose.yml`**
   - Extend AgentGuard base: Langfuse v3 (ClickHouse + worker + keeper), MLflow, Open WebUI, Ollama
   - Add new services: `redis:7-alpine`, `qdrant/qdrant:latest`, `aria-api` (FastAPI)
   - Single network: `aria-net`

3. **Message bus** (`bus/`)
   - Define `TaskRequest`, `TaskResult`, `ClarificationRequest`, `EscalateToHuman` as Pydantic models
   - Redis pub/sub broker with typed `publish()` / `subscribe()` methods

4. **Skill registry** (`skills/registry.py`)
   - `SkillSpec` dataclass: `name`, `description`, `input_schema`, `output_schema`, `risk_level` (LOW/MEDIUM/HIGH)
   - `SkillRegistry.load(agent_id)` reads skill specs; Orchestrator queries it for task routing

5. **Stub agents** — four agents with identity, system prompt, and empty `run()` method
   - Wire them to the bus; confirm round-trip message delivery

6. **Smoke test** — `pytest tests/test_bus.py` passes; `docker compose logs aria-api` shows agent startup

---

### Phase 2 — Tools + individual agent logic (Days 4–8)

**Goal:** Each agent can complete its own task in isolation.

#### Researcher agent
- `tools/search.py`: Tavily `TavilySearchResults` LangChain tool, top-5 results
- `tools/rag.py`:
  - Ingestion: chunk docs → embed (OpenAI/local) → upsert Qdrant collection
  - Retrieval: query → top-k chunks → return as `List[Document]`
- `agents/researcher.py`:
  - LangGraph `StateGraph` with nodes: `check_memory → web_search → rag_retrieve → summarise`
  - Writes summary + source list to session state
  - Skill: `web_search(query, max_results)`, `rag_retrieve(query, collection)`, `summarise(docs)`

#### Analyst agent
- `tools/sandbox.py`: E2B `Sandbox` — execute Python string, capture stdout/stderr/files
- `agents/analyst.py`:
  - Receives research summary + optional dataset from Orchestrator
  - Generates Python analysis code via LLM, executes in E2B sandbox
  - Parses results, computes DeepEval metrics if eval context provided
  - Skill: `run_python(code)`, `compute_metrics(output, reference)`, `chart(data, chart_type)`

#### Writer agent
- `tools/structured_output.py`: Pydantic schemas for `ReportSection`, `FullReport`, `Citation`
- `agents/writer.py`:
  - LangGraph loop: `draft → self_critique → revise` (max 2 iterations)
  - Self-critique uses a second LLM call with a rubric: accuracy, clarity, citation coverage
  - Outputs `FullReport` JSON + Markdown render
  - Skill: `draft_section(context, section_type)`, `self_critique(draft, rubric)`, `format_report(sections)`

#### Session memory
- `memory/session.py`: `LangGraphRedisCheckpointer` — checkpoint after every node execution
- `memory/longterm.py`: Qdrant collection `aria_memory` — stores past report summaries keyed by topic hash

---

### Phase 3 — Orchestrator + full pipeline (Days 9–12)

**Goal:** Submit a question via API; get a full report back.

1. **Orchestrator agent** (`agents/orchestrator.py`)
   - Receives user query → calls LLM to decompose into `TaskDAG` (JSON)
   - Routes each task to the right agent via the bus using skill registry lookup
   - Waits for `TaskResult` messages; assembles partial results
   - Detects conflicts (Researcher and Analyst disagree) → spawns a second Analyst for self-critique
   - Returns assembled `FullReport` to API

2. **Parallel execution** — Orchestrator can dispatch Researcher and Analyst concurrently via `asyncio.gather` when tasks are independent

3. **Human-in-the-loop** — if any agent emits `EscalateToHuman`, Orchestrator pauses the DAG and returns a `ClarificationRequest` to the API caller; resumes on `/resume` endpoint

4. **FastAPI endpoints** (`api/`)
   - `POST /run` — submit query, get `task_id`
   - `GET /status/{task_id}` — poll task state + partial results
   - `POST /resume/{task_id}` — provide human clarification
   - `GET /sessions` — list past sessions with summaries

5. **End-to-end test** — `pytest tests/test_agents.py` runs a full query and asserts:
   - Report has ≥ 3 sections
   - All sources cited
   - No PII in output
   - Langfuse trace exists for the run

---

### Phase 4 — Observability + guardrails (Days 13–15)

**Goal:** Every LLM call traced; injection and PII protected.

1. **Langfuse tracing** (`observability/tracing.py`)
   - Decorator `@trace_span(name, agent_id)` wraps every agent node
   - Logs: input tokens, output tokens, latency, model, cost
   - Tags each span with `agent_id`, `task_id`, `session_id`
   - Links to MLflow run for eval correlation

2. **Prompt injection guard** (`guardrails/injection.py`)
   - Heuristic + LLM-as-judge check on all user-supplied content before it enters any agent context
   - Blocks and logs on detection; returns safe error to caller

3. **PII masking** (`guardrails/pii.py`)
   - Presidio-based masking of email, phone, IBAN, name before LLM calls
   - Reversible substitution map stored in session (for de-masking in final report)

4. **Cost budget** — Orchestrator tracks token spend per task; aborts if budget exceeded; logs to MLflow

---

### Phase 5 — Evals + portfolio finish (Days 16–20)

**Goal:** Eval pipeline running in GitHub Actions; README tells a business story.

1. **Fast evals** (`evals/run_fast_evals.py`) — every PR
   - ROUGE-L score on report sections vs. reference answers
   - Exact-match on structured fields (citations present, section count)
   - Runs in < 2 minutes; fails PR if score drops > 5% from baseline

2. **Full evals** (`evals/run_full_evals.py`) — merge to main
   - DeepEval: `AnswerRelevancyMetric`, `FaithfulnessMetric`, `ContextualRecallMetric`
   - LLM-as-judge rubric on final report quality
   - Results logged to MLflow as a new baseline run

3. **GitHub Actions** (`.github/workflows/`)
   - `ci.yml`: lint → unit tests → fast evals → Docker build
   - `evals.yml`: full evals on merge to main; posts summary comment to PR

4. **README business story**
   - Lead with the problem: "business analysts spend 4–6 hours per research report"
   - Demo GIF: submit query → watch agents collaborate → receive report
   - Metrics section: eval scores, latency, cost-per-report
   - Architecture diagram (linked from this plan)

---

## New services added to Docker Compose

| Service | Image | Port | Purpose |
|---|---|---|---|
| `redis` | `redis:7-alpine` | 6379 | Session state + A2A message bus |
| `qdrant` | `qdrant/qdrant` | 6333 | Vector store (RAG + long-term memory) |
| `aria-api` | local build | 8000 | FastAPI orchestration entrypoint |

All other services (Langfuse, ClickHouse, MLflow, Open WebUI, Ollama) are inherited from your AgentGuard stack unchanged.

---

## Key dependencies

```toml
# pyproject.toml
[project]
dependencies = [
  "langchain>=0.3",
  "langgraph>=0.2",
  "langchain-openai",          # for OpenRouter via base_url override
  "langchain-community",
  "tavily-python",
  "qdrant-client>=1.9",
  "e2b-code-interpreter>=1.0",
  "deepeval>=0.21",
  "presidio-analyzer",
  "presidio-anonymizer",
  "langfuse>=2.0",
  "mlflow>=2.14",
  "fastapi>=0.111",
  "uvicorn[standard]",
  "redis>=5.0",
  "pydantic>=2.7",
]
```

---

## Environment variables

```dotenv
# .env.example

# LLM routing (OpenRouter — your existing setup)
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
OPENROUTER_API_KEY=sk-or-...

# Tools
TAVILY_API_KEY=tvly-...
E2B_API_KEY=e2b_...

# Observability (Langfuse v3 — your existing setup)
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_HOST=http://localhost:3000

# MLflow (your existing setup)
MLFLOW_TRACKING_URI=http://localhost:5000

# Redis (new)
REDIS_URL=redis://redis:6379/0

# Qdrant (new)
QDRANT_URL=http://qdrant:6333
QDRANT_COLLECTION_ARIA=aria_memory
```

---

## CLAUDE.md (drop in root)

```markdown
# ARIA project context

Multi-agent research assistant. Four LangGraph agents orchestrated via Redis pub/sub.

## Architecture
- Orchestrator decomposes queries into TaskDAG, routes via SkillRegistry
- Researcher: Tavily search + Qdrant RAG
- Analyst: E2B Python sandbox + DeepEval metrics
- Writer: draft → self-critique → revise loop

## LLM access
All LLM calls via LiteLLM pointing to OpenRouter (OPENROUTER_BASE_URL).
Default model: anthropic/claude-sonnet-4-6

## Running locally
docker compose up -d
uvicorn api.main:app --reload --port 8000

## Key constraints
- All user input passes through guardrails/ before reaching any agent
- Every agent node is wrapped with @trace_span for Langfuse
- E2B sandbox is the only place code executes — never os.system() or subprocess
- PII is masked before any LLM call; de-masked in final report only
```

---

## Portfolio story (one paragraph for LinkedIn / CV)

> Built ARIA, a production-grade multi-agent research assistant in Python/LangGraph.
> Four autonomous agents (Orchestrator, Researcher, Analyst, Writer) collaborate over a
> Redis message bus to decompose a business question, retrieve context from a Qdrant
> vector store, execute data analysis in an E2B sandbox, and produce a structured
> report with citations. Observability via Langfuse v3; eval pipeline (ROUGE + DeepEval
> LLM-as-judge) runs in GitHub Actions. Full harness: prompt injection detection, PII
> masking, session persistence, cost budgeting.

---

## What to build next (after MVP)

| Extension | Why it matters |
|---|---|
| MCP server exposing ARIA as a tool | Demonstrates MCP skills; any Claude client can call ARIA |
| Streaming SSE endpoint | Real-time progress feed — much better demo UX |
| RAG ingestion UI (drag-drop PDF) | Makes it instantly usable by non-technical SME clients |
| Swap Ollama models in for OpenRouter | Shows provider-neutral design; works offline for demos |
| Azure OpenAI backend option | Covers the Azure gap in your skill profile |
