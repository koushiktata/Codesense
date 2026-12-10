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

## Evaluation results

## Design decisions

## Security assumptions and limitations

## External services
