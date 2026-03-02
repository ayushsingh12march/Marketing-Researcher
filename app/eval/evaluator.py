"""Automated and manual-friendly evaluation utilities."""

from __future__ import annotations

import re
from typing import List
from uuid import uuid4

from app.agent.graph import AdCopyAgent
from app.schemas import EvaluateCase, EvaluateResponse, EvaluationMetrics


class Evaluator:
    def __init__(self, agent: AdCopyAgent) -> None:
        self.agent = agent

    def evaluate(self, cases: List[EvaluateCase]) -> EvaluateResponse:
        relevance_scores: List[float] = []
        tone_scores: List[float] = []
        compliance_flags: List[bool] = []
        citation_flags: List[bool] = []
        hallucination_flags: List[bool] = []
        sample_failures: List[str] = []

        for case in cases:
            request_id = f"eval-{uuid4().hex[:10]}"
            output = self.agent.run(request_id=request_id, request=case.input)

            rewrites = output.get("rewrites", [])
            if not rewrites:
                sample_failures.append("No rewrites generated for a case.")
                continue

            relevance_scores.append(self._relevance_score(case.input.ad_text, rewrites))

            for rewrite in rewrites:
                compliance = rewrite.get("compliance", {})
                tone_score = float(compliance.get("tone_score", 0.0))
                length_ok = bool(compliance.get("length_ok", False))
                banned_terms_ok = bool(compliance.get("banned_terms_ok", False))
                has_citations = bool(rewrite.get("citations"))

                tone_scores.append(tone_score)
                compliance_flags.append(length_ok and banned_terms_ok)
                citation_flags.append(has_citations)

                hallucination_risk = (not has_citations) or (len(str(rewrite.get("rationale", ""))) < 12)
                hallucination_flags.append(hallucination_risk)

                if not (length_ok and banned_terms_ok):
                    sample_failures.append(
                        f"Compliance miss for {rewrite.get('platform', 'unknown')}: "
                        f"length_ok={length_ok}, banned_terms_ok={banned_terms_ok}"
                    )

        metrics = EvaluationMetrics(
            relevance_avg=self._avg(relevance_scores),
            tone_alignment_avg=self._avg(tone_scores),
            platform_compliance_rate=self._bool_rate(compliance_flags),
            citation_coverage_rate=self._bool_rate(citation_flags),
            hallucination_rate_est=self._bool_rate(hallucination_flags),
        )

        manual_review_template = [
            "Does each platform output match the requested tone and objective?",
            "Are headline and primary text lengths aligned to platform expectations?",
            "Is the CTA specific and consistent with conversion intent?",
            "Do cited guidance sources plausibly support the generated rationale?",
            "Would a marketer ship this copy with minimal edits?",
        ]

        return EvaluateResponse(
            metrics=metrics,
            manual_review_template=manual_review_template,
            sample_failures=sample_failures[:8],
        )

    def _relevance_score(self, ad_text: str, rewrites: List[dict]) -> float:
        src_tokens = self._tokenize(ad_text)
        if not src_tokens:
            return 0.0

        overlap_scores: List[float] = []
        for rewrite in rewrites:
            combined = " ".join(
                [
                    str(rewrite.get("headline", "")),
                    str(rewrite.get("primary_text", "")),
                    str(rewrite.get("cta", "")),
                ]
            )
            out_tokens = self._tokenize(combined)
            overlap = len(src_tokens.intersection(out_tokens)) / len(src_tokens)
            overlap_scores.append(min(1.0, overlap + 0.25))

        return self._avg(overlap_scores)

    def _tokenize(self, text: str) -> set[str]:
        return {tok for tok in re.findall(r"[a-z0-9]+", text.lower()) if len(tok) > 2}

    def _avg(self, values: List[float]) -> float:
        if not values:
            return 0.0
        return round(sum(values) / len(values), 3)

    def _bool_rate(self, values: List[bool]) -> float:
        if not values:
            return 0.0
        return round(sum(1 for value in values if value) / len(values), 3)
