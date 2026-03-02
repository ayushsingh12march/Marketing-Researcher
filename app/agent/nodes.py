"""LangGraph node implementations for the ad-copy optimizer agent."""

from __future__ import annotations

import logging
import os
import re
from typing import Dict, List, Optional, TypedDict

from pydantic import BaseModel, Field

from app.knowledge.graph_rules import (
    build_platform_guidance,
    expand_retrieval_query,
    graph_context_summary,
)
from app.memory.feedback_store import FeedbackStore
from app.retrieval.chroma_store import ChromaRetrievalStore, RetrievedChunk
from app.schemas import ObjectiveEnum, PlatformEnum, RunAgentRequest, ToneEnum

try:
    from langchain_openai import ChatOpenAI

    HAS_LANGCHAIN_OPENAI = True
except Exception:  # pragma: no cover - optional dependency fallback
    HAS_LANGCHAIN_OPENAI = False
    ChatOpenAI = None  # type: ignore[assignment]


class PlatformPlan(BaseModel):
    platform: PlatformEnum
    plan: str = Field(..., min_length=12, max_length=320)


class PlanSchema(BaseModel):
    plans: List[PlatformPlan] = Field(default_factory=list)


class DraftSchema(BaseModel):
    headline: str
    primary_text: str
    cta: str
    rationale: str


class AgentState(TypedDict, total=False):
    request_id: str
    request: RunAgentRequest
    retrieval_query: str
    retrieved_chunks: List[RetrievedChunk]
    citations: List[str]
    graph_context: str
    memory_lessons: List[str]
    platform_plans: Dict[str, str]
    drafts: List[Dict[str, str]]
    rewrites: List[Dict[str, object]]
    global_notes: str
    final_output: Dict[str, object]


logger = logging.getLogger(__name__)


class LLMBridge:
    """Structured-output helper around ChatOpenAI with graceful fallback."""

    def __init__(self) -> None:
        self._chat_model = None
        self._plan_model = None
        self._draft_model = None

        if not HAS_LANGCHAIN_OPENAI:
            logger.warning("langchain-openai unavailable; using heuristic planning/generation.")
            return

        if not os.getenv("OPENAI_API_KEY"):
            logger.warning("OPENAI_API_KEY not set; using heuristic planning/generation.")
            return

        model = os.getenv("OPENAI_CHAT_MODEL", "gpt-4.1-mini")
        try:
            self._chat_model = ChatOpenAI(model=model, temperature=0.3)
            self._plan_model = self._chat_model.with_structured_output(
                PlanSchema,
                method="function_calling",
                include_raw=False,
            )
            self._draft_model = self._chat_model.with_structured_output(
                DraftSchema,
                method="function_calling",
                include_raw=False,
            )
            logger.info("LLMBridge initialized with model=%s", model)
        except Exception:
            self._chat_model = None
            self._plan_model = None
            self._draft_model = None
            logger.exception("LLMBridge initialization failed; using heuristic planning/generation.")

    @property
    def enabled(self) -> bool:
        return self._plan_model is not None and self._draft_model is not None

    def plan(
        self,
        request: RunAgentRequest,
        graph_context: str,
        memory_lessons: List[str],
        citations: List[str],
    ) -> Optional[Dict[str, str]]:
        if not self.enabled:
            return None

        target_platforms = [platform.value for platform in request.platforms]
        prompt = (
            "You are a marketing strategist. Create one compact plan per platform.\n"
            f"Tone: {request.tone.value}\n"
            f"Objective: {request.campaign.objective.value}\n"
            f"Platforms: {target_platforms}\n"
            f"Product: {request.campaign.product}\n"
            f"Audience: {request.campaign.audience}\n"
            f"Season: {request.campaign.season}\n"
            f"Ad text: {request.ad_text}\n"
            f"Graph context: {graph_context}\n"
            f"Memory lessons: {memory_lessons}\n"
            f"Knowledge citations: {citations}\n"
            "Return plans as objects with fields: platform, plan.\n"
            "Rules: include every requested platform exactly once, no extra platforms, "
            "plan must be concise and actionable."
        )

        try:
            response = self._plan_model.invoke(prompt)
            normalized = self._normalize_plan_response(response)
            missing = [platform for platform in target_platforms if platform not in normalized]
            if not missing:
                return normalized

            logger.warning(
                "LLM plan response missing platforms=%s; retrying plan step once.",
                missing,
            )
            retry_prompt = (
                f"{prompt}\nYou missed these platforms: {missing}. "
                "Return all requested platforms now."
            )
            retry_response = self._plan_model.invoke(retry_prompt)
            retry_normalized = self._normalize_plan_response(retry_response)
            for key, value in retry_normalized.items():
                normalized[key] = value

            if normalized:
                remaining_missing = [platform for platform in target_platforms if platform not in normalized]
                if remaining_missing:
                    logger.warning(
                        "LLM plan retry still missing platforms=%s; partial LLM plans will be used.",
                        remaining_missing,
                    )
                return normalized
            return None
        except Exception:
            logger.exception("LLM plan step failed; switching to heuristic plan for this request.")
            return None

    def draft(
        self,
        platform: PlatformEnum,
        plan: str,
        request: RunAgentRequest,
        headline_limit: int,
        primary_limit: int,
        cta_hint: str,
        memory_lessons: List[str],
    ) -> Optional[DraftSchema]:
        if not self.enabled:
            return None

        prompt = (
            "Rewrite marketing ad copy as structured output.\n"
            f"Platform: {platform.value}\n"
            f"Tone: {request.tone.value}\n"
            f"Objective: {request.campaign.objective.value}\n"
            f"Product: {request.campaign.product}\n"
            f"Audience: {request.campaign.audience}\n"
            f"Season: {request.campaign.season}\n"
            f"Input ad text: {request.ad_text}\n"
            f"Plan: {plan}\n"
            f"Memory lessons: {memory_lessons}\n"
            f"Headline max length: {headline_limit}\n"
            f"Primary text max length: {primary_limit}\n"
            f"CTA hint: {cta_hint}\n"
            "Keep rationale under 28 words."
        )

        try:
            return self._draft_model.invoke(prompt)
        except Exception:
            logger.exception(
                "LLM draft step failed for platform=%s; switching to heuristic draft.",
                platform.value,
            )
            return None

    def _normalize_plan_response(self, response: PlanSchema) -> Dict[str, str]:
        normalized: Dict[str, str] = {}
        for item in response.plans:
            text = item.plan.strip()
            if not text:
                continue
            normalized[item.platform.value] = text
        return normalized


class AgentNodes:
    def __init__(self, retrieval_store: ChromaRetrievalStore, feedback_store: FeedbackStore) -> None:
        self.retrieval_store = retrieval_store
        self.feedback_store = feedback_store
        self.llm = LLMBridge()
        logger.info("AgentNodes initialized (llm_enabled=%s)", self.llm.enabled)

    def validate_and_normalize(self, state: AgentState) -> AgentState:
        request = state["request"]
        return {
            "request": request,
            "request_id": state["request_id"],
        }

    def retrieve_guidance(self, state: AgentState) -> AgentState:
        request = state["request"]
        query = expand_retrieval_query(
            ad_text=request.ad_text,
            tone=request.tone,
            objective=request.campaign.objective,
            platforms=request.platforms,
            season=request.campaign.season,
            audience=request.campaign.audience,
        )
        chunks = self.retrieval_store.search(query, k=4)
        citations = list(dict.fromkeys([chunk.source for chunk in chunks]))
        memory_lessons = self.feedback_store.relevant_lessons(
            tone=request.tone.value,
            objective=request.campaign.objective.value,
            platforms=[platform.value for platform in request.platforms],
            limit=3,
        )
        logger.info(
            "Retrieved guidance for request context (citations=%d, memory_lessons=%d, platforms=%s)",
            len(citations),
            len(memory_lessons),
            [platform.value for platform in request.platforms],
        )

        return {
            "retrieval_query": query,
            "retrieved_chunks": chunks,
            "citations": citations,
            "graph_context": graph_context_summary(
                tone=request.tone,
                objective=request.campaign.objective,
                platforms=request.platforms,
            ),
            "memory_lessons": memory_lessons,
        }

    def plan_strategy(self, state: AgentState) -> AgentState:
        request = state["request"]
        llm_plans = self.llm.plan(
            request=request,
            graph_context=state.get("graph_context", ""),
            memory_lessons=state.get("memory_lessons", []),
            citations=state.get("citations", []),
        )

        plans: Dict[str, str] = {}
        heuristic_platforms: List[str] = []
        for platform in request.platforms:
            llm_plan = (llm_plans or {}).get(platform.value, "").strip()
            if llm_plan:
                plans[platform.value] = llm_plan
            else:
                heuristic_platforms.append(platform.value)
                plans[platform.value] = self._heuristic_plan(
                    platform,
                    request.tone,
                    request.campaign.objective,
                )

        if heuristic_platforms:
            logger.warning(
                "Using heuristic plans for platforms=%s request_id=%s",
                heuristic_platforms,
                state.get("request_id"),
            )
        else:
            logger.debug("Using LLM-generated platform plans for request_id=%s", state.get("request_id"))

        return {"platform_plans": plans}

    def generate_drafts(self, state: AgentState) -> AgentState:
        request = state["request"]
        plans = state.get("platform_plans", {})
        drafts: List[Dict[str, str]] = []

        for platform in request.platforms:
            guidance = build_platform_guidance(
                platform=platform,
                objective=request.campaign.objective,
                max_length_override=request.constraints.max_length_override,
            )
            plan = plans.get(platform.value, "Emphasize core value and clear CTA.")

            llm_draft = self.llm.draft(
                platform=platform,
                plan=plan,
                request=request,
                headline_limit=guidance.headline_limit,
                primary_limit=guidance.primary_text_limit,
                cta_hint=guidance.cta_hint,
                memory_lessons=state.get("memory_lessons", []),
            )

            if llm_draft is None:
                draft = self._heuristic_draft(
                    platform=platform,
                    request=request,
                    plan=plan,
                    cta_hint=guidance.cta_hint,
                )
                logger.info(
                    "Using heuristic draft for platform=%s request_id=%s",
                    platform.value,
                    state.get("request_id"),
                )
            else:
                draft = {
                    "platform": platform.value,
                    "headline": llm_draft.headline,
                    "primary_text": llm_draft.primary_text,
                    "cta": llm_draft.cta,
                    "rationale": llm_draft.rationale,
                }
                logger.debug(
                    "Using LLM draft for platform=%s request_id=%s",
                    platform.value,
                    state.get("request_id"),
                )
            drafts.append(draft)

        return {"drafts": drafts}

    def self_check_and_revise(self, state: AgentState) -> AgentState:
        request = state["request"]
        cleaned_rewrites: List[Dict[str, object]] = []
        retry_count = 0

        for draft in state.get("drafts", []):
            platform = PlatformEnum(draft["platform"])
            guidance = build_platform_guidance(
                platform=platform,
                objective=request.campaign.objective,
                max_length_override=request.constraints.max_length_override,
            )
            compliant = self._apply_compliance(
                draft=draft,
                tone=request.tone,
                guidance_headline=guidance.headline_limit,
                guidance_primary=guidance.primary_text_limit,
                banned_terms=request.constraints.banned_terms,
                cta_required=request.constraints.cta_required,
            )

            compliance = compliant.get("compliance", {})
            if not bool(compliance.get("length_ok")) or not bool(compliance.get("banned_terms_ok")):
                retry_count += 1
                retry_draft = self._retry_draft(
                    draft=draft,
                    platform=platform,
                    cta_hint=guidance.cta_hint,
                )
                compliant = self._apply_compliance(
                    draft=retry_draft,
                    tone=request.tone,
                    guidance_headline=guidance.headline_limit,
                    guidance_primary=guidance.primary_text_limit,
                    banned_terms=request.constraints.banned_terms,
                    cta_required=request.constraints.cta_required,
                )
            cleaned_rewrites.append(compliant)

        global_notes = (
            f"Generated {len(cleaned_rewrites)} rewrites using light Agentic RAG. "
            f"Retrieved {len(state.get('citations', []))} guidance sources. "
            f"Self-check retries: {retry_count}."
        )
        logger.info(
            "Self-check completed for request_id=%s (rewrites=%d, retries=%d)",
            state.get("request_id"),
            len(cleaned_rewrites),
            retry_count,
        )

        return {
            "rewrites": cleaned_rewrites,
            "global_notes": global_notes,
        }

    def finalize(self, state: AgentState) -> AgentState:
        response = {
            "request_id": state["request_id"],
            "rewrites": state.get("rewrites", []),
            "global_notes": state.get("global_notes", ""),
            "used_memory_lessons": state.get("memory_lessons", []),
        }
        return {"final_output": response}

    def _heuristic_plan(self, platform: PlatformEnum, tone: ToneEnum, objective: ObjectiveEnum) -> str:
        base = {
            PlatformEnum.META: "Lead with emotional benefit and a strong visual mental image.",
            PlatformEnum.GOOGLE: "Prioritize intent-aligned value with concise wording.",
            PlatformEnum.LINKEDIN: "Use professional outcome-led language with credibility cues.",
        }[platform]
        return f"{base} Keep tone {tone.value} and optimize for {objective.value}."

    def _heuristic_draft(
        self,
        platform: PlatformEnum,
        request: RunAgentRequest,
        plan: str,
        cta_hint: str,
    ) -> Dict[str, str]:
        tone_openers = {
            ToneEnum.FUN: "Ready to make this season unforgettable?",
            ToneEnum.PROFESSIONAL: "Drive measurable results this season.",
            ToneEnum.URGENT: "Act now before this seasonal window closes.",
            ToneEnum.PREMIUM: "Experience elevated quality designed for discerning buyers.",
        }

        objective_focus = {
            ObjectiveEnum.AWARENESS: "Capture attention with a memorable first impression",
            ObjectiveEnum.TRAFFIC: "Encourage high-intent clicks to your offer",
            ObjectiveEnum.CONVERSIONS: "Turn interest into confident purchases",
        }

        headline = f"{request.campaign.product} {request.campaign.season} pick"
        primary = (
            f"{tone_openers[request.tone]} {request.campaign.product} for {request.campaign.audience}. "
            f"{objective_focus[request.campaign.objective]}."
        )
        rationale = (
            f"Applied {request.tone.value} tone, {platform.value} style, and objective-driven CTA. "
            f"Plan: {plan[:90]}"
        )

        return {
            "platform": platform.value,
            "headline": headline,
            "primary_text": primary,
            "cta": cta_hint,
            "rationale": rationale,
        }

    def _apply_compliance(
        self,
        draft: Dict[str, str],
        tone: ToneEnum,
        guidance_headline: int,
        guidance_primary: int,
        banned_terms: List[str],
        cta_required: bool,
    ) -> Dict[str, object]:
        headline = self._remove_banned_terms(draft["headline"], banned_terms)
        primary_text = self._remove_banned_terms(draft["primary_text"], banned_terms)
        cta = self._remove_banned_terms(draft["cta"], banned_terms)
        rationale = draft["rationale"].strip()

        if not cta_required:
            cta = cta or ""
        elif not cta.strip():
            cta = "Learn more"

        headline = self._fit_length(headline, guidance_headline)
        primary_text = self._fit_length(primary_text, guidance_primary)

        compliance = {
            "length_ok": len(headline) <= guidance_headline and len(primary_text) <= guidance_primary,
            "banned_terms_ok": self._contains_no_banned_terms(
                " ".join([headline, primary_text, cta]),
                banned_terms,
            ),
            "tone_score": self._tone_score(" ".join([headline, primary_text, rationale]), tone),
        }

        return {
            "platform": draft["platform"],
            "headline": headline,
            "primary_text": primary_text,
            "cta": cta,
            "rationale": rationale,
            "citations": [],
            "compliance": compliance,
        }

    def _retry_draft(self, draft: Dict[str, str], platform: PlatformEnum, cta_hint: str) -> Dict[str, str]:
        sanitized = dict(draft)
        sanitized["headline"] = sanitized["headline"].replace("!", "").strip()
        sanitized["primary_text"] = sanitized["primary_text"].replace("!", "").strip()
        if not sanitized.get("cta", "").strip():
            sanitized["cta"] = cta_hint
        sanitized["rationale"] = (
            f"{sanitized.get('rationale', '').strip()} "
            f"Revised during self-check for {platform.value} compliance."
        ).strip()
        return sanitized

    def attach_citations(self, rewrites: List[Dict[str, object]], citations: List[str]) -> List[Dict[str, object]]:
        clipped = citations[:3]
        for rewrite in rewrites:
            rewrite["citations"] = clipped
        return rewrites

    def _fit_length(self, text: str, limit: int) -> str:
        if len(text) <= limit:
            return text.strip()
        truncated = text[:limit].rsplit(" ", 1)[0].strip()
        return truncated if truncated else text[:limit].strip()

    def _remove_banned_terms(self, text: str, banned_terms: List[str]) -> str:
        result = text
        for term in banned_terms:
            if not term:
                continue
            result = re.sub(re.escape(term), "", result, flags=re.IGNORECASE)
        result = re.sub(r"\s{2,}", " ", result)
        return result.strip(" ,;:-")

    def _contains_no_banned_terms(self, text: str, banned_terms: List[str]) -> bool:
        lower = text.lower()
        for term in banned_terms:
            if term and term.lower() in lower:
                return False
        return True

    def _tone_score(self, text: str, tone: ToneEnum) -> float:
        lexicon = {
            ToneEnum.FUN: {"wow", "let's", "fun", "bright", "enjoy", "unforgettable"},
            ToneEnum.PROFESSIONAL: {"results", "strategy", "trusted", "proven", "measurable"},
            ToneEnum.URGENT: {"now", "today", "soon", "limited", "ends"},
            ToneEnum.PREMIUM: {"premium", "crafted", "luxury", "exclusive", "elevated"},
        }

        tokens = {token for token in re.findall(r"[a-z']+", text.lower()) if len(token) > 2}
        hits = len(tokens.intersection(lexicon[tone]))
        score = 0.55 + (hits * 0.1)
        if tone == ToneEnum.FUN and "!" in text:
            score += 0.05
        return round(min(1.0, score), 2)
