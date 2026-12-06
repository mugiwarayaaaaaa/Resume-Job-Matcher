"""FastAPI service for resume / job description matching."""
from __future__ import annotations

import logging
import tempfile
import time
import uuid
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from pypdf import PdfReader

from .analyzer import ResumeAnalyzer
from .config import get_settings
from .schemas import AnalyzeRequest, AnalyzeResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("matcher")

app = FastAPI(
    title="Resume - Job Matcher",
    description="Scores a resume against a job description using embeddings and a structured LLM analysis.",
    version="1.0.0",
)


@lru_cache
def get_analyzer() -> ResumeAnalyzer:
    return ResumeAnalyzer(get_settings())


@app.middleware("http")
async def log_requests(request: Request, call_next):
    request_id = uuid.uuid4().hex[:8]
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    response.headers["X-Request-ID"] = request_id
    logger.info("%s %s -> %s in %.0f ms [%s]", request.method, request.url.path,
                response.status_code, elapsed_ms, request_id)
    return response


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(body: AnalyzeRequest, analyzer: ResumeAnalyzer = Depends(get_analyzer)):
    return analyzer.analyze(body.resume_text, body.job_description)


@app.post("/analyze/pdf", response_model=AnalyzeResponse)
async def analyze_pdf(
    resume: UploadFile = File(..., description="Resume as PDF"),
    job_description: str = Form(..., min_length=50),
    analyzer: ResumeAnalyzer = Depends(get_analyzer),
):
    if not (resume.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Resume must be a PDF file")
    content = await resume.read()
    if len(content) > 5 * 1024 * 1024:
        raise HTTPException(413, "File too large (max 5 MB)")

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(content)
        tmp_path = Path(tmp.name)
    try:
        text = "\n".join((page.extract_text() or "") for page in PdfReader(str(tmp_path)).pages)
    except Exception as exc:  # corrupt or encrypted PDF
        raise HTTPException(422, "Could not read the PDF") from exc
    finally:
        tmp_path.unlink(missing_ok=True)

    if len(text.strip()) < 50:
        raise HTTPException(422, "No extractable text found in the PDF (scanned image?)")
    return analyzer.analyze(text, job_description)
