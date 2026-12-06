import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.runnables import RunnableLambda

from app.analyzer import ResumeAnalyzer
from app.config import Settings
from app.schemas import LLMAnalysis, SkillGap

RESUME = "Python developer with FastAPI, SQL and machine learning experience. " * 3
JD = "We need an AI engineer with Python, LangChain, RAG and Docker experience. " * 3


def fake_llm_result(_inputs) -> LLMAnalysis:
    return LLMAnalysis(
        match_score=70,
        summary="Good Python base, missing LangChain and Docker.",
        matched_skills=["Python", "FastAPI"],
        missing_skills=[
            SkillGap(skill="Docker", importance="must_have", suggestion="Containerise a project.")
        ],
        strengths=["Backend experience"],
        resume_improvements=["Add a RAG project"],
    )


@pytest.fixture
def calls():
    return []


@pytest.fixture
def analyzer(calls):
    def chain_fn(inputs):
        calls.append(inputs)
        return fake_llm_result(inputs)

    return ResumeAnalyzer(
        Settings(),
        embeddings=DeterministicFakeEmbedding(size=32),
        chain=RunnableLambda(chain_fn),
    )
