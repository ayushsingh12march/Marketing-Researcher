"""Lightweight knowledge graph utilities for platform/tone/objective relationships."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

from app.schemas import ObjectiveEnum, PlatformEnum, ToneEnum


PRIMARY_TEXT_LIMITS: Dict[PlatformEnum, int] = {
    PlatformEnum.META: 125,
    PlatformEnum.GOOGLE: 90,
    PlatformEnum.LINKEDIN: 150,
}

HEADLINE_LIMITS: Dict[PlatformEnum, int] = {
    PlatformEnum.META: 40,
    PlatformEnum.GOOGLE: 30,
    PlatformEnum.LINKEDIN: 70,
}

DOMAIN_RELATIONS: Dict[str, Dict[str, List[str]]] = {
    "platform": {
        "meta": ["visual storytelling", "emotional hook", "clear CTA"],
        "google": ["high intent keyword", "direct value proposition", "concise copy"],
        "linkedin": ["professional tone", "credibility signal", "outcome-focused"],
    },
    "tone": {
        "fun": ["playful verbs", "short punchy phrasing"],
        "professional": ["clear benefit", "credible and specific language"],
        "urgent": ["time-sensitive framing", "honest urgency"],
        "premium": ["quality and exclusivity cues", "refined wording"],
    },
    "objective": {
        "awareness": ["memorability", "brand recall", "curiosity"],
        "traffic": ["click motivation", "clear next step", "benefit-first"],
        "conversions": ["offer clarity", "friction reduction", "strong CTA"],
    },
}


@dataclass(frozen=True)
class PlatformGuidance:
    platform: PlatformEnum
    headline_limit: int
    primary_text_limit: int
    cta_hint: str


def default_cta_for(platform: PlatformEnum, objective: ObjectiveEnum) -> str:
    cta_map = {
        PlatformEnum.META: {
            ObjectiveEnum.AWARENESS: "Learn more",
            ObjectiveEnum.TRAFFIC: "Shop now",
            ObjectiveEnum.CONVERSIONS: "Buy now",
        },
        PlatformEnum.GOOGLE: {
            ObjectiveEnum.AWARENESS: "Discover",
            ObjectiveEnum.TRAFFIC: "Explore",
            ObjectiveEnum.CONVERSIONS: "Order today",
        },
        PlatformEnum.LINKEDIN: {
            ObjectiveEnum.AWARENESS: "See details",
            ObjectiveEnum.TRAFFIC: "Visit page",
            ObjectiveEnum.CONVERSIONS: "Get started",
        },
    }
    return cta_map[platform][objective]


def build_platform_guidance(
    platform: PlatformEnum,
    objective: ObjectiveEnum,
    max_length_override: Dict[str, int] | None,
) -> PlatformGuidance:
    primary_limit = PRIMARY_TEXT_LIMITS[platform]
    if max_length_override and platform.value in max_length_override:
        primary_limit = max_length_override[platform.value]

    return PlatformGuidance(
        platform=platform,
        headline_limit=HEADLINE_LIMITS[platform],
        primary_text_limit=primary_limit,
        cta_hint=default_cta_for(platform, objective),
    )


def expand_retrieval_query(
    ad_text: str,
    tone: ToneEnum,
    objective: ObjectiveEnum,
    platforms: Sequence[PlatformEnum],
    season: str,
    audience: str,
) -> str:
    fragments: List[str] = [
        ad_text,
        f"tone {tone.value}",
        f"objective {objective.value}",
        f"season {season}",
        f"audience {audience}",
    ]

    fragments.extend(DOMAIN_RELATIONS["tone"].get(tone.value, []))
    fragments.extend(DOMAIN_RELATIONS["objective"].get(objective.value, []))

    for platform in platforms:
        fragments.append(platform.value)
        fragments.extend(DOMAIN_RELATIONS["platform"].get(platform.value, []))

    return " | ".join(dict.fromkeys(fragments))


def graph_context_summary(
    tone: ToneEnum,
    objective: ObjectiveEnum,
    platforms: Sequence[PlatformEnum],
) -> str:
    parts: List[str] = []
    parts.extend(DOMAIN_RELATIONS["tone"].get(tone.value, []))
    parts.extend(DOMAIN_RELATIONS["objective"].get(objective.value, []))
    for platform in platforms:
        parts.extend(DOMAIN_RELATIONS["platform"].get(platform.value, []))
    deduped = list(dict.fromkeys(parts))
    return "; ".join(deduped)
