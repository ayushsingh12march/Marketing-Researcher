"""Agent orchestration using LangGraph with sequential fallback."""

from __future__ import annotations

import importlib
import logging
import os
from typing import Any, Dict, Optional, Tuple, Type

from app.agent.nodes import AgentNodes, AgentState
from app.memory.feedback_store import FeedbackStore
from app.retrieval.chroma_store import ChromaRetrievalStore
from app.schemas import RunAgentRequest

try:
    from langgraph.graph import END, START, StateGraph

    HAS_LANGGRAPH = True
except Exception:  # pragma: no cover - optional dependency fallback
    HAS_LANGGRAPH = False
    END = "END"  # type: ignore[assignment]
    START = "START"  # type: ignore[assignment]
    StateGraph = None  # type: ignore[assignment]


def _resolve_langfuse_callback_handler() -> Tuple[Optional[Type[Any]], str]:
    candidates = [
        ("langfuse.langchain", "CallbackHandler"),
        ("langfuse.callback", "CallbackHandler"),
    ]

    errors = []
    for module_name, class_name in candidates:
        try:
            module = importlib.import_module(module_name)
            callback_class = getattr(module, class_name)
            return callback_class, ""
        except Exception as exc:  # pragma: no cover - optional dependency fallback
            errors.append(f"{module_name}.{class_name}: {exc!r}")

    return None, "; ".join(errors)


LangfuseCallbackHandler, LANGFUSE_IMPORT_ERROR = _resolve_langfuse_callback_handler()
HAS_LANGFUSE = LangfuseCallbackHandler is not None

logger = logging.getLogger(__name__)
TRACE_RUN_NAME = "marketing_research_workflow"


class AdCopyAgent:
    def __init__(self, retrieval_store: ChromaRetrievalStore, feedback_store: FeedbackStore) -> None:
        self.nodes = AgentNodes(retrieval_store=retrieval_store, feedback_store=feedback_store)
        self._langfuse_callback = self._init_langfuse_callback()
        self._compiled_graph = self._build_graph() if HAS_LANGGRAPH else None
        if self._compiled_graph is None:
            logger.warning("LangGraph unavailable; using sequential agent fallback path.")
        else:
            logger.info("LangGraph workflow compiled successfully.")

    def _build_graph(self):
        workflow = StateGraph(AgentState)

        workflow.add_node("validate", self.nodes.validate_and_normalize)
        workflow.add_node("retrieve", self.nodes.retrieve_guidance)
        workflow.add_node("plan", self.nodes.plan_strategy)
        workflow.add_node("generate", self.nodes.generate_drafts)
        workflow.add_node("self_check", self.nodes.self_check_and_revise)
        workflow.add_node("attach_citations", self._attach_citations)
        workflow.add_node("finalize", self.nodes.finalize)

        workflow.add_edge(START, "validate")
        workflow.add_edge("validate", "retrieve")
        workflow.add_edge("retrieve", "plan")
        workflow.add_edge("plan", "generate")
        workflow.add_edge("generate", "self_check")
        workflow.add_edge("self_check", "attach_citations")
        workflow.add_edge("attach_citations", "finalize")
        workflow.add_edge("finalize", END)

        return workflow.compile()

    def _attach_citations(self, state: AgentState) -> AgentState:
        rewrites = self.nodes.attach_citations(
            rewrites=state.get("rewrites", []),
            citations=state.get("citations", []),
        )
        return {"rewrites": rewrites}

    def _init_langfuse_callback(self):
        if not HAS_LANGFUSE:
            logger.info(
                "Langfuse SDK unavailable; Langfuse tracing disabled. Import errors: %s",
                LANGFUSE_IMPORT_ERROR or "n/a",
            )
            return None

        public_key = os.getenv("LANGFUSE_PUBLIC_KEY")
        secret_key = os.getenv("LANGFUSE_SECRET_KEY")
        host = os.getenv("LANGFUSE_HOST")

        if not public_key or not secret_key:
            logger.info("LANGFUSE_PUBLIC_KEY/SECRET_KEY not set; Langfuse tracing disabled.")
            return None

        try:
            callback_kwargs = {
                "public_key": public_key,
                "secret_key": secret_key,
            }
            if host:
                callback_kwargs["host"] = host
            callback = LangfuseCallbackHandler(**callback_kwargs)
            logger.info("Langfuse tracing enabled (host=%s).", host or "default")
            return callback
        except Exception:
            logger.exception("Failed to initialize Langfuse callback; tracing disabled.")
            return None

    def _build_workflow_config(self, request_id: str, request: RunAgentRequest) -> Dict[str, Any]:
        tags = ["marketing-researcher", "run-agent", request.tone.value, request.campaign.objective.value]
        tags.extend([platform.value for platform in request.platforms])
        metadata = {
            "request_id": request_id,
            "user_id": request.user_id,
            "tone": request.tone.value,
            "objective": request.campaign.objective.value,
            "platforms": [platform.value for platform in request.platforms],
            "langfuse_environment": os.getenv("LANGFUSE_TRACING_ENVIRONMENT", "default"),
        }

        config: Dict[str, Any] = {
            "run_name": TRACE_RUN_NAME,
            "tags": tags,
            "metadata": metadata,
        }
        if self._langfuse_callback is not None:
            config["callbacks"] = [self._langfuse_callback]

        return config

    def run(self, request_id: str, request: RunAgentRequest) -> Dict[str, Any]:
        initial_state: AgentState = {"request_id": request_id, "request": request}
        workflow_config = self._build_workflow_config(request_id=request_id, request=request)

        if self._compiled_graph is not None:
            result = self._compiled_graph.invoke(initial_state, config=workflow_config)
            return result["final_output"]

        state: AgentState = initial_state
        for step in [
            self.nodes.validate_and_normalize,
            self.nodes.retrieve_guidance,
            self.nodes.plan_strategy,
            self.nodes.generate_drafts,
            self.nodes.self_check_and_revise,
            self._attach_citations,
            self.nodes.finalize,
        ]:
            state.update(step(state))

        return state["final_output"]
