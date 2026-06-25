# ARIA — project context for Claude Code

Multi-agent autonomous research assistant.
Four LangGraph agents collaborate over a Redis pub/sub message bus.

## Architecture summary
- **Orchestrator** — decomposes user query into a TaskDAG, routes via SkillRegistry
- **Researcher**   — Tavily web search + Qdrant RAG retrieval
- **Analyst**      — E2B Python sandbox + DeepEval quality metrics
- **Writer**       — draft → self-critique → revise loop, structured JSON output

## Key patterns
- All A2A messages are typed Pydantic models (bus/messages.py)
- Agents inherit BaseAgent (agents/base.py) — do not duplicate lifecycle logic
- Skills are registered via SkillSpec in each agent's register_skills() method
- Every agent node is wrapped with trace_span() from observability/tracing.py
- E2B sandbox is the ONLY place code executes — never os.system() or subprocess
- PII is masked before any LLM call (guardrails/pii.py) — Phase 4

## LLM access
All LLM calls via LiteLLM proxy at http://litellm:4000/v1
Model aliases defined in litellm_config.yaml:
  aria/primary    → deepseek-v4-flash    (Orchestrator, Writer)
  aria/fast       → claude-haiku-4-5    (Researcher, high-volume)
  aria/reasoning  → gemini-2.5-pro      (Analyst, code tasks)
  aria/local      → qwen2.5:14b         (offline fallback via Ollama)
  aria/embed      → text-embedding-3-small

## Running locally
docker compose up -d
uvicorn api.main:app --reload --port 8000
# API docs: http://localhost:8000/docs
# Langfuse: http://localhost:3000
# MLflow:   http://localhost:5000
# Qdrant:   http://localhost:6333/dashboard

## Testing
pytest tests/test_bus.py -k "not integration"   # fast, no Redis needed
pytest tests/test_bus.py -m integration          # needs: docker compose up -d redis

## Phase status
- Phase 1 ✅  Skeleton: bus, registry, stub agents, FastAPI, Docker Compose
- Phase 2 ✅  Tools: Tavily, Qdrant RAG, E2B sandbox, agent logic
- Phase 3 ✅  Orchestrator: TaskDAG, /run endpoint, full pipeline
- Phase 4 ✅  Guardrails: injection detection, PII masking, cost budget
- Phase 5 ✅  Evals: ROUGE fast evals, DeepEval full evals, GitHub Actions
