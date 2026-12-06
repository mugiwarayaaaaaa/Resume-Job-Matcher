import pytest

from app.analyzer import (
    LRUCache,
    blend_scores,
    cache_key,
    cosine_similarity,
    scale_similarity,
)
from tests.conftest import JD, RESUME


def test_cosine_similarity_basic():
    assert cosine_similarity([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)
    assert cosine_similarity([0, 0], [1, 1]) == 0.0


def test_scale_similarity_clamps():
    assert scale_similarity(0.0) == 0.0
    assert scale_similarity(1.0) == 100.0
    assert scale_similarity(0.5) == 50.0


def test_blend_scores():
    assert blend_scores(80, 40, 0.25) == 70
    assert blend_scores(100, 100, 0.3) == 100


def test_lru_cache_evicts_oldest():
    cache = LRUCache(2)
    sentinel = object()
    cache.set("a", sentinel)
    cache.set("b", sentinel)
    cache.get("a")
    cache.set("c", sentinel)
    assert cache.get("b") is None
    assert cache.get("a") is sentinel


def test_cache_key_differs_per_input():
    assert cache_key("a", "b") != cache_key("b", "a")


def test_analyze_returns_blended_result(analyzer):
    result = analyzer.analyze(RESUME, JD)
    assert result.match_score == 70
    assert 0 <= result.final_score <= 100
    assert result.missing_skills[0].skill == "Docker"
    assert result.cached is False


def test_second_identical_call_hits_cache(analyzer, calls):
    analyzer.analyze(RESUME, JD)
    second = analyzer.analyze(RESUME, JD)
    assert second.cached is True
    assert len(calls) == 1
