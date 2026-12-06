# Resume - Job Matcher (LLM + Embeddings)

An API that scores how well a resume matches a job description and explains why. It combines
**semantic similarity from embeddings** with a **schema-validated structured analysis from an LLM**
(matched skills, missing skills with importance, strengths, and concrete resume edits).

**Stack:** Python, OpenAI LLM + embeddings API, LangChain (prompt templates, structured output), Pydantic, FastAPI, Docker, GitHub Actions, pytest

## How it works

```
resume + job description
   |-- embeddings -> cosine similarity -> semantic score (0-100)
   '-- prompt -> LLM with structured output (Pydantic schema) -> match score, skill gaps, suggestions
final_score = (1 - w) * llm_score + w * semantic_score     (w = SEMANTIC_WEIGHT, default 0.3)
```

Highlights:
- **Structured output**: the LLM is constrained to a Pydantic schema, so responses are always valid, typed JSON.
- **Hybrid scoring** reduces the variance of using an LLM score alone.
- **Prompt-injection awareness**: resume and job text are treated as data in the system prompt.
- **Cost control**: input truncation, an LRU cache for repeated requests, and API retries/timeouts.
- **Observability**: request IDs and latency logging middleware.
- PDF upload endpoint with size and file-type validation.
- Tested offline with fake embeddings and a stubbed chain (no API key needed in CI).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env     # add your OPENAI_API_KEY
uvicorn app.main:app --reload
```

```bash
# text input
curl -X POST http://localhost:8000/analyze -H "Content-Type: application/json" \
  -d "{\"resume_text\": \"$(cat samples/resume.txt)\", \"job_description\": \"$(cat samples/job_description.txt)\"}"

# PDF resume
curl -F "resume=@my_resume.pdf" -F "job_description=$(cat samples/job_description.txt)" \
  http://localhost:8000/analyze/pdf
```

Example response (abridged):
```json
{
  "match_score": 55,
  "summary": "Strong Python backend base, but no evidence of LLM, RAG or Docker work.",
  "matched_skills": ["Python", "FastAPI", "Flask"],
  "missing_skills": [{"skill": "LangChain", "importance": "must_have", "suggestion": "Build a small RAG app."}],
  "semantic_similarity": 48.3,
  "final_score": 53,
  "cached": false
}
```

## Deploy

**Docker:** `docker build -t resume-job-matcher . && docker run -p 8000:8000 --env-file .env resume-job-matcher`

**Render (free tier):** push to GitHub, choose *New > Blueprint*, select the repo (uses `render.yaml`), and set `OPENAI_API_KEY`.

The container also runs on AWS App Runner, Azure Container Apps or Google Cloud Run: it listens on `$PORT` and exposes `/health`.

## Tests

```bash
pytest -q
```

## License
MIT
