from __future__ import annotations

import importlib

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBACK_DB_PATH", str(tmp_path / "feedback.db"))
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path / "chroma"))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    from app import main

    importlib.reload(main)
    with TestClient(main.app) as test_client:
        yield test_client


def _sample_payload():
    return {
        "ad_text": "Upgrade your wardrobe with lightweight summer essentials at a better price.",
        "tone": "fun",
        "platforms": ["meta", "google"],
        "campaign": {
            "product": "Linen Shirts",
            "audience": "young urban shoppers",
            "objective": "conversions",
            "season": "summer",
        },
        "constraints": {
            "cta_required": True,
            "max_length_override": {"meta": 120, "google": 80},
            "banned_terms": ["cheap"],
        },
        "user_id": "user-123",
    }


def test_health_route(client: TestClient):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "version" in body


def test_run_agent_success(client: TestClient):
    response = client.post("/run-agent", json=_sample_payload())
    assert response.status_code == 200

    body = response.json()
    assert body["request_id"].startswith("req-")
    assert len(body["rewrites"]) == 2
    assert all("compliance" in rewrite for rewrite in body["rewrites"])
    assert all("citations" in rewrite for rewrite in body["rewrites"])


def test_run_agent_validation_error(client: TestClient):
    payload = _sample_payload()
    payload.pop("tone")

    response = client.post("/run-agent", json=payload)
    assert response.status_code == 422


def test_feedback_loop_surfaces_memory_lesson(client: TestClient):
    first = client.post("/run-agent", json=_sample_payload())
    request_id = first.json()["request_id"]

    feedback_payload = {
        "request_id": request_id,
        "user_id": "user-123",
        "ratings": {"overall": 2, "tone_alignment": 2, "platform_fit": 3},
        "corrections": "Use a brighter opening and stronger urgency for summer shoppers.",
    }
    feedback_response = client.post("/feedback", json=feedback_payload)
    assert feedback_response.status_code == 200
    assert feedback_response.json()["stored"] is True

    second = client.post("/run-agent", json=_sample_payload())
    assert second.status_code == 200
    assert second.json()["used_memory_lessons"]


def test_evaluate_route(client: TestClient):
    payload = {
        "cases": [
            {
                "input": _sample_payload(),
                "reference_notes": "Should keep energetic language and conversion intent.",
            }
        ]
    }

    response = client.post("/evaluate", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert "metrics" in body
    assert set(body["metrics"].keys()) == {
        "relevance_avg",
        "tone_alignment_avg",
        "platform_compliance_rate",
        "citation_coverage_rate",
        "hallucination_rate_est",
    }
