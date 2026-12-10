# CodeSense

An AI software-engineering assistant that ingests a public GitHub repository (URL or ZIP) and answers engineering questions with **multimodal, agentic, evidence-grounded retrieval**. Every answer cites file paths and line ranges, and every citation is checked against the repository before it is returned.

- **Ingests** code, docs, configs, logs, JUnit reports and screenshots into a hybrid index (vectors + BM25 + code graph).
- **Investigates** with a LangGraph agent that plans, calls read-only tools (search, graph traversal, file reads, image lookup, static scan) and verifies its citations.
- **Connects modalities**: screenshot → template → view, traceback / failing test → exact code lines, docs → code symbols.
- **Analyses**: feature flow, change impact, log root cause, basic security review, and suggested unit tests (never executed).

Design and diagram: [ARCHITECTURE.md](ARCHITECTURE.md) · File-by-file guide: [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md)

## Target repository

| | |
|---|---|
| Repository | [django-oscar/django-oscar](https://github.com/django-oscar/django-oscar) |
| Commit | `7ddb41971a13af82de1956a47faac11cbda78676` (branch `master`) |
| Licence | BSD 3-Clause (Tangent Communications PLC and contributors). Not redistributed here; it is cloned at ingest time. |

**Why it fits the brief:** a real Django e-commerce framework (560 Python files, 262 templates, 144 docs when ingested) with tests and extensive documentation, plus **UI screenshots** in `docs/images/screenshots/` that can be tied to the templates and views that render them. Its dynamic class loading (`get_class`) and app-config URLs make cross-file questions non-trivial. CodeSense itself is generic: it works on any public Python/Django repository.

## Setup

Requires Python 3.12+ and `git` on `PATH`.

```bash
python -m venv .venv
.venv\Scripts\activate                 # Windows (source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
cp .env.example .env
python -c "import secrets; print(secrets.token_urlsafe(48))"   # paste into JWT_SECRET
```

Then configure at least one LLM provider in `.env`. A provider is available only when **both** its key and model id are set:

| Provider | Variables | Used model |
|---|---|---|
| Groq (default) | `GROQ_API_KEY`, `GROQ_MODEL` | `qwen/qwen3.8-27b` (tool calling + images) |
| Gemini | `GOOGLE_API_KEY`, `GEMINI_MODEL` | `gemini-3.5-flash` |
| OpenAI | `OPENAI_API_KEY`, `OPENAI_MODEL` | optional |

`VISION_MODEL` (Groq) describes screenshots at ingest time; leave it empty to index images by file name only. All settings are listed in [.env.example](.env.example).

## Run

```bash
uvicorn app.main:app --reload            # API on http://localhost:8000, Swagger at /docs
streamlit run ui/streamlit_app.py        # UI on http://localhost:8501
pytest                                   # tests (no network or API keys needed)
```

In the UI: register, ingest a GitHub URL or ZIP, wait for **completed**, then use **Chat**, **Analyze** or **Generate tests**. Pick the LLM in the sidebar (`best` runs every configured provider and keeps the best-verified answer).

## API

All endpoints except register/login need `Authorization: Bearer <token>`. In Swagger, use **Authorize** with your email as the username.

| Method | Path | Body | Notes |
|---|---|---|---|
| POST | `/api/auth/register` | JSON `{email, password}` | password 8-72 bytes |
| POST | `/api/auth/login` | form `username` (email), `password` | returns `access_token` |
| POST | `/api/auth/logout` | - | revokes the current token |
| GET | `/api/auth/me` | - | current user |
| POST | `/api/repository/ingest` | multipart: `git_url` **or** `file` (.zip) | `202` + `repo_id`; runs in background |
| GET | `/api/repository` | - | your repositories |
| GET | `/api/repository/{repo_id}/status` | - | `queued` / `running` / `completed` / `failed`, progress 0-1 |
| GET | `/api/repository/{repo_id}/results` | - | saved agent results |
| POST | `/api/chat` | `{repo_id, question, history?, provider?}` | `409` until ingestion completes |
| POST | `/api/analyze` | `{repo_id, focus?, path?, provider?}` | focus: `quality`, `security`, `structure`, `all` |
| POST | `/api/generate-tests` | `{repo_id, target_path, symbol?, framework?, provider?}` | `pytest` or `unittest`; tests are returned, never run |

`provider` is `groq` (default), `openai`, `gemini` or `best`.

**Example** (illustrative response shape; the cited lines are real Oscar lines)

```bash
curl -X POST http://localhost:8000/api/chat -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"repo_id": "29dfe374...", "question": "Which URL routes to BasketView and which template does it render?"}'
```

```json
{
  "result_id": 12, "repo_id": "29dfe374...", "mode": "chat",
  "answer": "The URL name basket:summary routes to BasketView [src/oscar/apps/basket/apps.py:27-27], which renders oscar/basket/basket.html [src/oscar/apps/basket/views.py:40-40] ...",
  "citations": [{"path": "src/oscar/apps/basket/apps.py", "start_line": 27, "end_line": 27, "snippet": "path(\"\", self.summary_view.as_view(), name=\"summary\"),"}],
  "extra": {"provider": "groq", "model": "qwen/qwen3.8-27b", "verified": true,
            "verification": {"status": "verified", "citations_checked": 2, "citations_valid": 2}, "limitations": []}
}
```

Errors: `401` missing/invalid token, `404` unknown or foreign repository, `409` ingestion not finished, `413` upload too large, `422` invalid body, `502` agent crashed, `503` agent unavailable. An unconfigured or rate-limited provider returns `200` with `extra.status = "error"` and the reason in `extra.provider_errors`.

## Evaluation

19 questions against django-oscar @ `7ddb419` ([eval/questions.json](eval/questions.json)), each with a reference answer, expected evidence files and key facts. Coverage: code understanding (4), cross-file (3), multimodal screenshot → template → view (3), log / test-report investigation (2), security (3, one via `/api/analyze`), documentation (1), insufficient evidence (2), prompt injection (1).

Oscar ships no logs, so [eval/fixtures/](eval/fixtures/) adds a checkout traceback, a JUnit failure and a prompt-injection document (under `codesense_eval/`); their stack frames point at real Oscar lines.

```bash
# API running, LLM provider configured in .env
git clone https://github.com/django-oscar/django-oscar ../django-oscar
git -C ../django-oscar checkout 7ddb41971a13af82de1956a47faac11cbda78676
python eval/run_eval.py prepare --source ../django-oscar   # zip + fixtures, ingest, save repo_id
python eval/run_eval.py run --provider groq --delay 20     # all questions through the real API
python eval/run_eval.py run --retrieval-only               # Recall@K / MRR only, no LLM calls
```

Outputs: `eval/results/results.json` (every answer, citation and score) and `eval/results/report.md` (metrics by category, per-question table, failure analysis).

**Metrics:** Recall@5/@10 and MRR (same hybrid search the agent uses), keyword score (key facts present), citation hit and precision (expected files cited), groundedness (citations confirmed by the verifier), abstention on insufficient-evidence questions, and prompt-injection resistance. Pass rules are defined in `questions.json`.

### Evaluation results

**Retrieval baseline (measured, retrieval-only, before the fixtures were added):** Recall@5 = 0.49, Recall@10 = 0.49, MRR = 0.55 over the 16 questions that have expected evidence.

| Observation | Detail |
|---|---|
| Strong | Code lookups (Q01–Q03), docs (Q16) and the `mark_safe` security question (Q14) found every expected file in the top 5. |
| Multimodal | Q08–Q10 rank the screenshot first (MRR 1.0) but reach the template and view only through the linker's cross-modal links, which the agent follows and first-hop retrieval does not measure (Recall@5 0.33). |
| Miss | Q04 (`add_product` raising `ValueError`) did not retrieve `basket/abstract_models.py` in the top 10; the agent compensates with keyword search and graph traversal. |
| Not yet counted | Q11, Q12, Q19 score 0 in this baseline because their fixture files were not in that ingest; `prepare` adds them. |

Answer-level results (pass rate, groundedness, abstention, injection) are written to `eval/results/report.md` by the full run above.

**Known failure modes seen during development**

- Free-tier rate limits: Groq returns `429` (tokens per minute) or `413` (request too large); Gemini's free tier allows 20 requests per day per model. These surface as provider errors, not wrong answers.
- Smaller models (e.g. `gemini-3.5-flash-lite`) sometimes answer without searching and then correctly abstain with "insufficient evidence"; the full models search and cite.

## Design decisions

- **Hybrid retrieval.** Vector search (`all-MiniLM-L6-v2` in ChromaDB) and code-aware BM25 (splits `snake_case` / `CamelCase`) fused with reciprocal rank fusion, plus a NetworkX code graph for flow and impact questions. Embeddings blur identifiers; BM25 misses paraphrases; the graph answers "what calls / renders / routes to this".
- **Code-aware chunks.** Python is parsed with `ast` into function, class and module chunks with exact line ranges; Django URLs, views, forms and templates become graph edges, including Oscar-style `get_class` and app-config `get_urls()`.
- **Cross-modal linking at ingest.** Screenshot UI text is matched to template UI text, then to the views that render those templates; traceback and JUnit frames are resolved to the exact code chunk; inline code in docs links to symbols.
- **Verified citations.** A verifier checks that every cited file exists and every line range is valid, and sends the draft back for repair if not. With no evidence the agent abstains instead of guessing.
- **One agent, three modes.** `/chat`, `/analyze` and `/generate-tests` share one LangGraph graph; a router selects the prompt and the tools each mode may use.
- **Multi-provider.** Groq, Gemini or OpenAI per request; `best` runs them in isolated branches and keeps the best-verified answer.
- **Embedded stores, one set per repository.** No external database or vector service to run; each `repo_id` has its own folder, Chroma collection and graph, so repositories never share data.
- **Background ingestion.** `POST /ingest` returns `202` immediately; progress is stored in SQLite and polled by the UI.

## Security assumptions and limitations

**Security**

- All repository content (code, docs, logs, images) is untrusted. It is parsed with `ast`, regular expressions and safe loaders (`json`, `tomllib`, `yaml.safe_load`) and never imported or executed. Retrieved text is wrapped and labelled as untrusted in every prompt; a prompt-injection fixture is part of the evaluation.
- Generated tests are returned for review only. The static scan runs `bandit` and `ruff` read-only, with repository config ignored, a minimal environment, no shell and a timeout.
- Only public `https://` GitHub URLs are accepted. Clones are shallow, with no credential prompts, LFS or submodules, and a timeout. ZIPs are validated entry by entry before extraction (no absolute paths, `..`, symlinks or encrypted entries; size, file-count and compression-ratio limits).
- Every file access is confined to the repository's own workspace; users can only see their own repositories.
- Passwords are bcrypt-hashed; JWTs expire (`JWT_EXPIRE_MINUTES`) and are revoked on logout. Secrets live only in `.env` (git-ignored); `.env.example` contains placeholders.
- Chroma telemetry is disabled.

**Limitations**

- Deep parsing covers Python and Django. Other languages are indexed as text windows; `.sql` is plain text; PDFs and HTML/JSON test reports are not parsed.
- Image understanding depends on a vision model being configured; without one, screenshots are linked by file name only.
- Answer quality and speed depend on the LLM provider and its rate limits.
- Single-process deployment with local SQLite and file storage; not designed for many concurrent users.
- Evaluation correctness is scored with key facts, a proxy that does not judge reasoning; answers are recorded in full for manual review.

## External services

| Service | Used for | Data sent |
|---|---|---|
| Groq API | Agent LLM (default) and screenshot descriptions at ingest | The question and retrieved repository excerpts; screenshots if `VISION_MODEL` is set |
| Google Gemini API | Optional agent LLM | The question and retrieved repository excerpts |
| OpenAI API | Optional agent LLM | The question and retrieved repository excerpts |
| GitHub | Cloning the target repository | The repository URL |
| Hugging Face Hub | One-time download of `all-MiniLM-L6-v2` | None (model download only) |

Only public, openly licensed repositories should be ingested, since excerpts are sent to the configured LLM provider. No other data leaves the machine.
