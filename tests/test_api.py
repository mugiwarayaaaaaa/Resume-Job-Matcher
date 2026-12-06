from fastapi.testclient import TestClient

from app.main import app, get_analyzer
from tests.conftest import JD, RESUME


def client_for(analyzer):
    app.dependency_overrides[get_analyzer] = lambda: analyzer
    return TestClient(app)


def test_health(analyzer):
    assert client_for(analyzer).get("/health").json() == {"status": "ok"}


def test_analyze_endpoint(analyzer):
    res = client_for(analyzer).post(
        "/analyze", json={"resume_text": RESUME, "job_description": JD}
    )
    assert res.status_code == 200
    body = res.json()
    assert body["match_score"] == 70
    assert "final_score" in body
    assert "x-request-id" in res.headers


def test_validation_error_on_short_text(analyzer):
    res = client_for(analyzer).post(
        "/analyze", json={"resume_text": "short", "job_description": "short"}
    )
    assert res.status_code == 422


def test_pdf_endpoint_rejects_non_pdf(analyzer):
    res = client_for(analyzer).post(
        "/analyze/pdf",
        files={"resume": ("resume.txt", b"hello", "text/plain")},
        data={"job_description": JD},
    )
    assert res.status_code == 400
