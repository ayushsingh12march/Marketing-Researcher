# Executed Curl Validation Flow

This document captures the exact validation flow executed against the API and what each step demonstrates.

## Prerequisite
Start the server:

```bash
poetry run uvicorn app.main:app --reload
```

## 1. Service Health Check
Command:

```bash
curl -s http://127.0.0.1:8000/health
```

Observed output:

```json
{"status":"ok","version":"0.1.0"}
```

What this confirms:
- FastAPI app is running and reachable.
- Versioned backend is available for demo/grading.

## 2. Baseline Agent Run (Before Feedback Memory)
Command:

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

Observed highlights:
- `request_id`: `req-ef4c6a01989c`
- 2 rewrites returned (`meta`, `google`)
- `citations` present (knowledge grounding)
- `compliance` present and valid (`length_ok=true`, `banned_terms_ok=true`)
- `used_memory_lessons=[]` (empty before feedback)

What this confirms:
- Core agent route works.
- Multi-platform generation + compliance + citations are working.
- No feedback memory applied yet (expected).

## 3. Store Feedback for Learning Loop
Command:

```bash
curl -s -X POST http://127.0.0.1:8000/feedback \
  -H "Content-Type: application/json" \
  -d '{
    "request_id": "req-ef4c6a01989c",
    "user_id": "demo-user",
    "ratings": {"overall": 2, "tone_alignment": 2, "platform_fit": 3},
    "corrections": "Use a brighter opening and stronger urgency for summer shoppers."
  }'
```

Observed output:

```json
{"stored":true,"lesson_extracted":"Use a brighter opening and stronger urgency for summer shoppers"}
```

What this confirms:
- Feedback linked to an existing run context was persisted.
- A reusable lesson was extracted into memory storage.

## 4. Evaluate Endpoint Run
Command:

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
          "constraints": {"cta_required": true, "banned_terms": []}
        },
        "reference_notes": "Prefer concise, professional messaging."
      }
    ]
  }'
```

Observed output:

```json
{
  "metrics": {
    "relevance_avg": 0.393,
    "tone_alignment_avg": 0.75,
    "platform_compliance_rate": 1.0,
    "citation_coverage_rate": 1.0,
    "hallucination_rate_est": 0.0
  },
  "manual_review_template": [
    "Does each platform output match the requested tone and objective?",
    "Are headline and primary text lengths aligned to platform expectations?",
    "Is the CTA specific and consistent with conversion intent?",
    "Do cited guidance sources plausibly support the generated rationale?",
    "Would a marketer ship this copy with minimal edits?"
  ],
  "sample_failures": []
}
```

What this confirms:
- Automated evaluation metrics pipeline works.
- Manual review checklist is returned (hybrid evaluation requirement).
- No sample failures for this case.

## 5. Run Agent Again to Verify Memory Usage
Command:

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

Observed highlight:
- `used_memory_lessons`: `["Use a brighter opening and stronger urgency for summer shoppers"]`

What this confirms:
- Adaptation loop is functioning at runtime.
- Prior feedback influences future generations for matching context.

## Validation Summary
- Required backend/API route works (`/run-agent`).
- Agentic, retrieval-grounded generation is operational.
- Knowledge-grounded citations are returned.
- Feedback memory loop works across requests.
- Evaluation endpoint provides quantitative + qualitative review outputs.
