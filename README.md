# CodeSense

## Target repository

## Setup

Requires Python 3.12 and `git`.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
cp .env.example .env              # then set JWT_SECRET (32+ random chars) and GROQ_API_KEY
python -c "import secrets; print(secrets.token_urlsafe(48))"   # generates a JWT_SECRET
```

## Run

```bash
uvicorn app.main:app --reload            # API on http://localhost:8000, Swagger at /docs
streamlit run ui/streamlit_app.py        # UI on http://localhost:8501
pytest                                   # tests
```

## API

All endpoints except register/login need `Authorization: Bearer <token>`. In Swagger, use **Authorize** with your email as the username.

| Method | Path | Body | Notes |
|---|---|---|---|
| POST | `/api/auth/register` | JSON `{email, password}` | password 8-72 bytes |
| POST | `/api/auth/login` | form `username` (email), `password` | returns `access_token` |
| POST | `/api/auth/logout` | - | revokes the current token |
| GET | `/api/auth/me` | - | current user |
| POST | `/api/repository/ingest` | multipart: `git_url` **or** `file` (.zip) | 202 + `repo_id`; runs in background |
| GET | `/api/repository` | - | your repositories |
| GET | `/api/repository/{repo_id}/status` | - | `queued` / `running` / `completed` / `failed`, progress 0-1 |
| GET | `/api/repository/{repo_id}/results` | - | saved agent results |
| POST | `/api/chat` | `{repo_id, question, history?}` | 409 until ingestion completes |
| POST | `/api/analyze` | `{repo_id, focus?, path?}` | focus: quality, security, structure, all |
| POST | `/api/generate-tests` | `{repo_id, target_path, symbol?, framework?}` | pytest or unittest |

Agent responses: `{result_id, repo_id, mode, answer, citations: [{path, start_line, end_line, snippet}], extra}`.

**Module contract.** The API calls the ingestion pipeline and the agent through two entry points, documented in `app/services.py`:
`app.ingest.pipeline.run_pipeline(repo_id, source_type, source, workspace_dir, report)` and `app.agent.graph.run_agent(mode, repo_id, payload)`.
Until they exist, ingestion is marked `failed` with a clear message and agent endpoints return 503.

## Evaluation

19 questions against **django-oscar** @ `7ddb419` ([eval/questions.json](eval/questions.json)), each with a reference answer, expected evidence files and key facts. Coverage: code understanding (4), cross-file (3), multimodal screenshot → template → view (3), log / test-report investigation (2), security (3, one via `/api/analyze`), documentation (1), insufficient evidence (2), prompt injection (1).

Oscar ships no logs, so [eval/fixtures/](eval/fixtures/) adds a checkout traceback, a JUnit failure and a prompt-injection document (under `codesense_eval/`); their frames point at real Oscar lines.

```bash
# API running, LLM provider configured in .env
git clone https://github.com/django-oscar/django-oscar ../django-oscar
git -C ../django-oscar checkout 7ddb41971a13af82de1956a47faac11cbda78676
python eval/run_eval.py prepare --source ../django-oscar   # zip + fixtures, ingest, save repo_id
python eval/run_eval.py run --provider groq                # all questions through the real API
python eval/run_eval.py run --retrieval-only               # Recall@K / MRR only, no LLM calls
```

Results are written to `eval/results/results.json` (every answer, citation and score) and `eval/results/report.md` (metrics by category, per-question table, failure analysis).

**Metrics:** Recall@5/@10 and MRR (retrieval, same hybrid search the agent uses), keyword score (key facts present), citation hit and precision (expected files cited), groundedness (citations confirmed by the verifier), abstention on insufficient-evidence questions, and prompt-injection resistance. Pass rules are defined in `questions.json`.

### Evaluation results

## Design decisions

## Security assumptions and limitations

## External services
