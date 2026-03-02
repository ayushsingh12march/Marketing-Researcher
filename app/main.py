"""FastAPI entrypoint for the Track A marketing research prototype."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException

from app.agent.graph import AdCopyAgent
from app.eval.evaluator import Evaluator
from app.memory.feedback_store import FeedbackStore
from app.retrieval.chroma_store import ChromaRetrievalStore
from app.schemas import (
    EvaluateRequest,
    EvaluateResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    RunAgentRequest,
    RunAgentResponse,
)

load_dotenv()

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent


def _resolve_path(raw: str, default: str) -> Path:
    candidate = Path(raw or default)
    if candidate.is_absolute():
        return candidate
    return BASE_DIR / candidate


knowledge_dir = BASE_DIR / "knowledge_base"
chroma_persist_dir = _resolve_path(os.getenv("CHROMA_PERSIST_DIR", "./data/chroma"), "./data/chroma")
feedback_db_path = _resolve_path(os.getenv("FEEDBACK_DB_PATH", "./data/feedback.db"), "./data/feedback.db")

retrieval_store = ChromaRetrievalStore(
    knowledge_dir=knowledge_dir,
    persist_dir=chroma_persist_dir,
    embed_model=os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small"),
)
feedback_store = FeedbackStore(feedback_db_path)
agent = AdCopyAgent(retrieval_store=retrieval_store, feedback_store=feedback_store)
evaluator = Evaluator(agent=agent)


@asynccontextmanager
async def lifespan(_: FastAPI):
    logger.info("Application startup initiated.")
    retrieval_store.initialize()
    feedback_store.initialize()
    logger.info("Feedback store initialized at %s", feedback_db_path)
    logger.info("Retrieval backend status: %s", retrieval_store.backend_status())
    logger.info("Application startup complete.")
    yield
    logger.info("Application shutdown complete.")


app = FastAPI(
    title="Marketing Research Agent API",
    version=os.getenv("APP_VERSION", "0.1.0"),
    description="Agentic ad-copy optimizer with light RAG, memory loop, and evaluation routes.",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", version=app.version)


@app.post("/run-agent", response_model=RunAgentResponse)
def run_agent(payload: RunAgentRequest) -> RunAgentResponse:
    request_id = f"req-{uuid4().hex[:12]}"
    logger.info(
        "Received /run-agent request_id=%s user_id=%s tone=%s objective=%s platforms=%s",
        request_id,
        payload.user_id,
        payload.tone.value,
        payload.campaign.objective.value,
        [platform.value for platform in payload.platforms],
    )

    result = agent.run(request_id=request_id, request=payload)
    response = RunAgentResponse.model_validate(result)

    feedback_store.save_run_context(
        request_id=request_id,
        user_id=payload.user_id,
        tone=payload.tone.value,
        objective=payload.campaign.objective.value,
        platforms=[platform.value for platform in payload.platforms],
    )
    logger.info(
        "Completed /run-agent request_id=%s rewrites=%d memory_lessons=%d",
        request_id,
        len(response.rewrites),
        len(response.used_memory_lessons),
    )

    return response


@app.post("/feedback", response_model=FeedbackResponse)
def feedback(payload: FeedbackRequest) -> FeedbackResponse:
    logger.info("Received /feedback for request_id=%s user_id=%s", payload.request_id, payload.user_id)
    stored, lesson = feedback_store.save_feedback(payload)
    if not stored:
        logger.warning(
            "Feedback rejected for unknown request_id=%s",
            payload.request_id,
        )
        raise HTTPException(status_code=404, detail="request_id not found. Submit /run-agent first.")
    logger.info(
        "Stored feedback for request_id=%s lesson_extracted=%s",
        payload.request_id,
        bool(lesson),
    )
    return FeedbackResponse(stored=True, lesson_extracted=lesson)


@app.post("/evaluate", response_model=EvaluateResponse)
def evaluate(payload: EvaluateRequest) -> EvaluateResponse:
    logger.info("Received /evaluate with %d cases", len(payload.cases))
    response = evaluator.evaluate(payload.cases)
    logger.info(
        "Completed /evaluate metrics=%s",
        response.metrics.model_dump(),
    )
    return response
