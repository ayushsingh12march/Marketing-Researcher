# Marketing Researcher: Agentic Ad-Copy Optimizer

FastAPI backend prototype for Track A (Research + Prototype). It rewrites ad copy per platform using a light Agentic RAG workflow with optional LangGraph/LangChain/OpenAI integrations and a deterministic local fallback.

## Features
- `POST /run-agent` for structured ad-copy rewrites (`meta`, `google`, `linkedin`)
- `POST /feedback` to store user feedback and extract reusable memory lessons
- `POST /evaluate` for hybrid evaluation metrics + manual review checklist
- `GET /health` for service status
- Local knowledge base retrieval using Chroma (+ lexical fallback)
- Lightweight domain knowledge graph utilities for retrieval/context enrichment

## Project Layout
- `app/main.py` - FastAPI app and routes
- `app/schemas.py` - Pydantic models
- `app/agent/` - LangGraph orchestration and nodes
- `app/retrieval/chroma_store.py` - retrieval/indexing
- `app/knowledge/graph_rules.py` - knowledge graph mappings
- `app/memory/feedback_store.py` - SQLite memory loop
- `app/eval/evaluator.py` - evaluation metrics and checklist
- `knowledge_base/` - local guidance documents
- `docs/technical_writeup.md` - 400-500 word submission write-up
- `docs/curl_demo_flow.md` - exact validated curl flow with interpretation
- `tests/` - API and flow tests

## Setup
1. Install dependencies:
```bash
poetry install
```

2. Configure environment:
```bash
cp .env.example .env
```
- Set `OPENAI_API_KEY` in `.env` for model-backed generation and embeddings.
- Set Langfuse values (`LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST`, `LANGFUSE_TRACING_ENVIRONMENT`) for tracing.
- Set `LOG_LEVEL=DEBUG` to view detailed fallback/LLM and retrieval-path logs.

3. Run API:
```bash
poetry run uvicorn app.main:app --reload
```

## Workflow Tracing
Langfuse trace name: `marketing_research_workflow`

![Langfuse tracing reference](langfuse_tracing.png)

## Curl Walkthrough
Health check:
```bash
curl -s http://127.0.0.1:8000/health
```

For the complete executed validation sequence (including observed outputs and interpretation), see:
- `docs/curl_demo_flow.md`

Run agent:
```bash
curl -s -X POST http://127.0.0.1:8000/run-agent \
  -H "Content-Type: application/json" \
  -d '{
    "ad_text": "Upgrade your wardrobe with lightweight summer essentials at a better price.",
    "tone": "fun",
    "platforms": ["meta", "google"],
    "campaign": {
      "product": "Linen Shirts",
      "audience": "young urban shoppers",
      "objective": "conversions",
      "season": "summer"
    },
    "constraints": {
      "cta_required": true,
      "max_length_override": {"meta": 120, "google": 90},
      "banned_terms": ["cheap"]
    },
    "user_id": "demo-user"
  }'
```

Store feedback (replace `req-...` with real request id):
```bash
curl -s -X POST http://127.0.0.1:8000/feedback \
  -H "Content-Type: application/json" \
  -d '{
    "request_id": "req-xxxxxxxxxxxx",
    "user_id": "demo-user",
    "ratings": {"overall": 2, "tone_alignment": 2, "platform_fit": 3},
    "corrections": "Use a brighter opening and stronger urgency for summer shoppers."
  }'
```

Evaluate sample cases:
```bash
curl -s -X POST http://127.0.0.1:8000/evaluate \
  -H "Content-Type: application/json" \
  -d '{
    "cases": [
      {
        "input": {
          "ad_text": "Refresh your wardrobe with breathable seasonal styles.",
          "tone": "professional",
          "platforms": ["linkedin"],
          "campaign": {
            "product": "Summer Blazers",
            "audience": "young professionals",
            "objective": "traffic",
            "season": "summer"
          },
          "constraints": {
            "cta_required": true,
            "banned_terms": []
          }
        },
        "reference_notes": "Prefer concise, professional messaging."
      }
    ]
  }'
```

## Tests
```bash
poetry run pytest
```

## Notes
- If `OPENAI_API_KEY` is missing, the app uses heuristic generation + lexical retrieval fallback.
- Feedback memory is stored in local SQLite (`FEEDBACK_DB_PATH`).
- Chroma persistence directory is controlled by `CHROMA_PERSIST_DIR`.
- Startup logs now print retrieval backend status (`chroma_openai` vs `lexical_fallback`).
