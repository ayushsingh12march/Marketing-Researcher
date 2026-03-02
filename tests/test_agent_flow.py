from __future__ import annotations

from pathlib import Path

from app.agent.graph import AdCopyAgent
from app.memory.feedback_store import FeedbackStore
from app.retrieval.chroma_store import ChromaRetrievalStore
from app.schemas import RunAgentRequest


def _request_payload():
    return {
        "ad_text": "Discover our limited summer collection for comfort-first travel days.",
        "tone": "fun",
        "platforms": ["meta"],
        "campaign": {
            "product": "Travel Tees",
            "audience": "frequent weekend travelers",
            "objective": "conversions",
            "season": "summer",
        },
        "constraints": {
            "cta_required": True,
            "max_length_override": {"meta": 50},
            "banned_terms": ["unforgettable"],
        },
    }


def test_agent_applies_compliance_rules(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    repo_root = Path(__file__).resolve().parents[1]
    retrieval = ChromaRetrievalStore(
        knowledge_dir=repo_root / "knowledge_base",
        persist_dir=tmp_path / "chroma",
    )
    memory = FeedbackStore(tmp_path / "feedback.db")

    retrieval.initialize()
    memory.initialize()

    agent = AdCopyAgent(retrieval_store=retrieval, feedback_store=memory)
    request = RunAgentRequest.model_validate(_request_payload())

    output = agent.run(request_id="req-local-123", request=request)
    rewrite = output["rewrites"][0]

    assert len(rewrite["primary_text"]) <= 50
    assert "unforgettable" not in " ".join(
        [rewrite["headline"], rewrite["primary_text"], rewrite["cta"]]
    ).lower()
    assert rewrite["compliance"]["length_ok"] is True
    assert rewrite["compliance"]["banned_terms_ok"] is True
    assert rewrite["citations"]
