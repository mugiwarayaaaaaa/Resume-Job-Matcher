"""Pydantic models: API contracts and the structured output the LLM must produce."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class SkillGap(BaseModel):
    skill: str = Field(description="Skill or requirement from the job description")
    importance: Literal["must_have", "nice_to_have"]
    suggestion: str = Field(description="One concrete way the candidate can close this gap")


class LLMAnalysis(BaseModel):
    """Structured output produced by the LLM (validated by Pydantic)."""

    match_score: int = Field(ge=0, le=100, description="Overall fit of the resume for the job")
    summary: str = Field(description="Two sentence assessment of the fit")
    matched_skills: list[str] = Field(description="Job requirements clearly evidenced in the resume")
    missing_skills: list[SkillGap] = Field(description="Requirements absent or weak in the resume")
    strengths: list[str] = Field(description="Strongest selling points for this job")
    resume_improvements: list[str] = Field(description="Specific, actionable edits to the resume")


class AnalyzeRequest(BaseModel):
    resume_text: str = Field(..., min_length=50)
    job_description: str = Field(..., min_length=50)


class AnalyzeResponse(LLMAnalysis):
    semantic_similarity: float = Field(description="Embedding cosine similarity, scaled 0-100")
    final_score: int = Field(description="Blend of LLM score and semantic similarity, 0-100")
    cached: bool = False
