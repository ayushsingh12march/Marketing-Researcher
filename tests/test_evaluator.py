from __future__ import annotations

from pathlib import Path

from app.agent.graph import AdCopyAgent
from app.eval.evaluator import Evaluator
from app.memory.feedback_store import FeedbackStore
from app.retrieval.chroma_store import ChromaRetrievalStore
from app.schemas import EvaluateCase, RunAgentRequest


def test_evaluator_returns_metric_bundle(tmp_path, monkeypatch):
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
    evaluator = Evaluator(agent=agent)

    request = RunAgentRequest.model_validate(
        {
            "ad_text": "Refresh your wardrobe with breathable seasonal styles designed for long days out.",
            "tone": "professional",
            "platforms": ["google", "linkedin"],
            "campaign": {
                "product": "Summer Blazers",
                "audience": "young professionals",
                "objective": "traffic",
                "season": "summer",
            },
            "constraints": {
                "cta_required": True,
                "banned_terms": [],
            },
        }
    )

    result = evaluator.evaluate(
        [
            EvaluateCase(
                input=request,
                reference_notes="Focus on clear value and concise platform-ready copy.",
            )
        ]
    )

    assert 0.0 <= result.metrics.relevance_avg <= 1.0
    assert 0.0 <= result.metrics.tone_alignment_avg <= 1.0
    assert len(result.manual_review_template) == 5
