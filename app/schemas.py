"""Pydantic schemas for API requests and responses."""

from __future__ import annotations

from enum import Enum
from typing import Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


class ToneEnum(str, Enum):
    FUN = "fun"
    PROFESSIONAL = "professional"
    URGENT = "urgent"
    PREMIUM = "premium"


class PlatformEnum(str, Enum):
    META = "meta"
    GOOGLE = "google"
    LINKEDIN = "linkedin"


class ObjectiveEnum(str, Enum):
    AWARENESS = "awareness"
    TRAFFIC = "traffic"
    CONVERSIONS = "conversions"


class CampaignDetails(BaseModel):
    product: str = Field(..., min_length=2, max_length=120)
    audience: str = Field(..., min_length=2, max_length=120)
    objective: ObjectiveEnum
    season: str = Field(..., min_length=2, max_length=40)


class Constraints(BaseModel):
    cta_required: bool = True
    max_length_override: Optional[Dict[str, int]] = None
    banned_terms: List[str] = Field(default_factory=list)

    @field_validator("max_length_override")
    @classmethod
    def validate_length_override(cls, value: Optional[Dict[str, int]]) -> Optional[Dict[str, int]]:
        if value is None:
            return value

        valid_platforms = {platform.value for platform in PlatformEnum}
        for key, limit in value.items():
            if key not in valid_platforms:
                raise ValueError(f"Unknown platform in max_length_override: {key}")
            if limit <= 0:
                raise ValueError("Length override values must be positive")
        return value

    @field_validator("banned_terms")
    @classmethod
    def normalize_banned_terms(cls, value: List[str]) -> List[str]:
        return [term.strip().lower() for term in value if term.strip()]


class RunAgentRequest(BaseModel):
    ad_text: str = Field(..., min_length=8, max_length=800)
    tone: ToneEnum
    platforms: List[PlatformEnum] = Field(..., min_length=1)
    campaign: CampaignDetails
    constraints: Constraints = Field(default_factory=Constraints)
    user_id: Optional[str] = Field(default=None, max_length=128)

    @field_validator("platforms")
    @classmethod
    def validate_platforms_unique(cls, value: List[PlatformEnum]) -> List[PlatformEnum]:
        if len(set(value)) != len(value):
            raise ValueError("platforms must not contain duplicates")
        return value


class ComplianceReport(BaseModel):
    length_ok: bool
    banned_terms_ok: bool
    tone_score: float = Field(..., ge=0.0, le=1.0)


class RewriteOutput(BaseModel):
    platform: PlatformEnum
    headline: str
    primary_text: str
    cta: str
    rationale: str
    citations: List[str] = Field(default_factory=list)
    compliance: ComplianceReport


class RunAgentResponse(BaseModel):
    request_id: str
    rewrites: List[RewriteOutput]
    global_notes: str
    used_memory_lessons: List[str] = Field(default_factory=list)


class FeedbackRatings(BaseModel):
    overall: int = Field(..., ge=1, le=5)
    tone_alignment: int = Field(..., ge=1, le=5)
    platform_fit: int = Field(..., ge=1, le=5)


class FeedbackRequest(BaseModel):
    request_id: str = Field(..., min_length=8, max_length=80)
    user_id: Optional[str] = Field(default=None, max_length=128)
    ratings: FeedbackRatings
    corrections: Optional[str] = Field(default=None, max_length=500)


class FeedbackResponse(BaseModel):
    stored: bool
    lesson_extracted: Optional[str] = None


class EvaluateCase(BaseModel):
    input: RunAgentRequest
    reference_notes: Optional[str] = Field(default=None, max_length=500)


class EvaluateRequest(BaseModel):
    cases: List[EvaluateCase] = Field(..., min_length=1, max_length=30)


class EvaluationMetrics(BaseModel):
    relevance_avg: float = Field(..., ge=0.0, le=1.0)
    tone_alignment_avg: float = Field(..., ge=0.0, le=1.0)
    platform_compliance_rate: float = Field(..., ge=0.0, le=1.0)
    citation_coverage_rate: float = Field(..., ge=0.0, le=1.0)
    hallucination_rate_est: float = Field(..., ge=0.0, le=1.0)


class EvaluateResponse(BaseModel):
    metrics: EvaluationMetrics
    manual_review_template: List[str]
    sample_failures: List[str]


class HealthResponse(BaseModel):
    status: str
    version: str
