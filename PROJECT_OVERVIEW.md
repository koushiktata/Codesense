# CodeSense: Project Overview

CodeSense is an AI software-engineering assistant. You give it a public GitHub repository (URL or ZIP); it indexes the code, docs, configs, logs, test reports and screenshots, and then answers engineering questions with citations to exact files and line ranges. It is built for the *CodeSense Multimodal Agentic RAG* hackathon brief and is evaluated against **django-oscar**, but nothing in it is specific to that repository.

This document walks through every file in the repo. For the design and the diagram, see [ARCHITECTURE.md](ARCHITECTURE.md). For setup and API usage, see [README.md](README.md).

Requirement IDs such as `FR-3.3` refer to the functional requirements extracted from the problem statement (see [Requirements](#requirements-reference) at the end).

---

## 1. How it works in one minute

```
 Streamlit UI ──► FastAPI (JWT auth) ──► POST /ingest ──► background pipeline
                                                           fetch → walk → parse → link → embed
                                                           writes: chunks, vectors, graph, Chroma
                         └──► POST /chat | /analyze | /generate-tests
                                   └──► LangGraph agent ──► stores (hybrid search, graph, file reads)
                                                         └─► verified answer + citations
```

1. **Ingest.** The API saves the request in SQLite and starts the pipeline in the background. The pipeline fetches the repo safely, classifies every file, parses each one into **chunks** (a piece of text plus path, line range, kind and modality), links chunks across modalities (screenshot → template → view, traceback → code, doc → code), embeds them, and writes the index to disk.
2. **Ask.** The agent endpoints call the LangGraph agent. The agent plans, calls tools backed by the **stores** (vector + BM25 search, code-graph traversal, safe file reads, static scan), and a verifier checks every citation before the answer is returned.

## 2. Status

| Area | Owner | Status |
|---|---|---|
| API, auth, SQLite, UI | client-fastapi | Done, tested |
| Fetch, walk, parsers, linker, embedder, pipeline | ingestion | Done, tested |
| Stores (read layer for the agent) | stores | Done, tested |
| LangGraph agent (`app/agent/`) | agent | **Not started** (stub files) |
| Evaluation (`eval/`) | - | **Not started** (stub files) |
| Verifier tests (`tests/test_verifier.py`) | agent | **Not started** |

Test suite: 200 passing, 1 skipped (network test, enabled with `CODESENSE_NETWORK_TESTS=1`).

## 3. Repository layout

```
Codesense/
├── ARCHITECTURE.md          design + Mermaid diagram
├── PROJECT_OVERVIEW.md      this file
├── README.md                setup, run, API reference
├── requirements.txt         Python dependencies
├── .env.example             configuration placeholders (no secrets)
├── .gitignore
├── app/
│   ├── main.py              FastAPI app
│   ├── config.py            settings from environment
│   ├── db.py                SQLite
│   ├── schemas.py           request/response models
│   ├── auth.py              JWT auth + auth routes
│   ├── services.py          API ↔ pipeline/agent contract
│   ├── routes/
│   │   ├── repository.py    ingest, status, list, results
│   │   └── agent.py         chat, analyze, generate-tests
│   ├── ingest/
│   │   ├── pipeline.py      orchestrates ingestion, writes the index
│   │   ├── fetch.py         git clone / safe ZIP extraction
│   │   ├── walker.py        walk + classify files
│   │   ├── chunk.py         Chunk data model
│   │   ├── linker.py        cross-modal links
│   │   ├── embedder.py      embeddings + Chroma writer
│   │   └── parsers/
│   │       ├── code.py          Python AST
│   │       ├── django_parser.py Django URLs/views/forms/templates
│   │       ├── docs.py          Markdown/RST/text + config files
│   │       ├── logs.py          tracebacks, log errors, JUnit XML
│   │       └── vision.py        screenshots via vision model
│   ├── stores/
│   │   ├── __init__.py      get_index() / RepoIndex / hybrid search
│   │   ├── workspace.py     per-repo directories, safe paths, line reads
│   │   ├── vector.py        Chroma (or numpy) semantic search
│   │   ├── bm25.py          keyword search
│   │   └── graph.py         code-graph traversal
│   └── agent/               (stubs) LangGraph agent
│       ├── graph.py
│       ├── nodes.py
│       ├── tools.py
│       └── prompts.py
├── ui/streamlit_app.py      Streamlit front end
├── eval/                    (stubs) evaluation
│   ├── run_eval.py
│   └── questions.json
└── tests/                   pytest suite
```

---

## 4. File-by-file

### 4.1 Project root

| File | Purpose |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | The system diagram (clients, API, ingestion, stores, agent), component descriptions, a code map from diagram nodes to files, and request flows. Satisfies the "high-level architecture diagram" submission item. |
| [README.md](README.md) | Setup (venv, `.env`, generating `JWT_SECRET`), run commands for API/UI/tests, and the full endpoint table. Sections for target repo, evaluation results, design decisions, security and external services are still to be filled in. |
| [requirements.txt](requirements.txt) | FastAPI stack, auth (`python-jose`, `bcrypt`), parsing (`networkx`, `pyyaml`, `pillow`), retrieval (`chromadb`, `rank-bm25`, `sentence-transformers`), tests (`pytest`, `httpx`). `git` must be on `PATH`. |
| [.env.example](.env.example) | Every setting with a placeholder: JWT secret/expiry, Groq key and model names, data dir, upload and fetch limits, parse limits, embedding backend, UI's `API_URL`. Real values go in `.env`, which is git-ignored (FR-7.4). |
| [.gitignore](.gitignore) | Keeps `.env`, `data/` (all ingested repos and indexes), virtualenvs and caches out of git. |

### 4.2 API service: `app/`

| File | Purpose | FRs |
|---|---|---|
| [main.py](app/main.py) | Creates the FastAPI app, initialises SQLite and the data directories on startup, mounts the auth/repository/agent routers, exposes `/health`. Swagger UI at `/docs`. | FR-6.6 |
| [config.py](app/config.py) | `Settings` (pydantic-settings) read from env / `.env`: auth, model names, storage paths (`data/codesense.db`, `data/uploads`, `data/workspaces`), fetch limits (upload size, extracted size, file count, compression ratio, clone timeout), parse limits, embedding backend. `get_settings()` is cached. | FR-7.4, FR-1.2 |
| [db.py](app/db.py) | SQLite with four tables: `users`, `repositories` (status, stage, progress, error, metadata), `results` (saved agent answers), `revoked_tokens` (logout). One connection per call, so request handlers and the background pipeline can use it at the same time. | FR-1.6, FR-7.5 |
| [schemas.py](app/schemas.py) | Pydantic models with validation: `UserCreate` (email + 8-72 byte password), `Token`, `IngestResponse`, `RepoStatus`, `Citation` (path, start/end line, snippet), `ChatRequest`, `AnalyzeRequest` (focus: quality/security/structure/all), `GenerateTestsRequest`, `AgentResponse`. | FR-6.6 |
| [auth.py](app/auth.py) | bcrypt password hashing, JWT creation/validation with `python-jose`, `get_current_user` dependency used by every protected route, and `/api/auth/register`, `/login`, `/logout` (revokes the token's `jti`), `/me`. Login uses a dummy hash for unknown emails so response time does not reveal which accounts exist. | FR-7.1–7.5 |
| [services.py](app/services.py) | The contract between the API and the other modules. `run_ingestion()` calls `app.ingest.pipeline.run_pipeline(...)` and records progress/failure in SQLite; `run_agent()` calls `app.agent.graph.run_agent(mode, repo_id, payload)` and normalises the result to `{answer, citations, extra}`. If a module is missing, ingestion is marked failed and agent routes return 503 instead of crashing. | FR-6.1–6.5 |
| [routes/repository.py](app/routes/repository.py) | `POST /api/repository/ingest` accepts either `git_url` (public https only, so the server cannot be pointed at local files or internal hosts) or a ZIP upload (streamed to disk with a size cap and magic-byte check), returns `202` with a `repo_id`, and starts the background task. Also `GET` list, `/{repo_id}/status`, `/{repo_id}/results`. Users can only see their own repositories. | FR-6.1, FR-6.2, FR-1.1, FR-1.2, FR-8.3 |
| [routes/agent.py](app/routes/agent.py) | `POST /api/chat`, `/api/analyze`, `/api/generate-tests`. Each checks ownership and that ingestion has completed (`409` otherwise), calls the agent through `services.run_agent`, saves the result, and returns `AgentResponse`. Sync handlers, so the slow agent runs in a worker thread. | FR-6.3–6.5 |

### 4.3 Ingestion pipeline: `app/ingest/`

Runs as a background task. Repository code is only read and parsed; it is never imported or executed (FR-8.2).

| File | Purpose | FRs |
|---|---|---|
| [pipeline.py](app/ingest/pipeline.py) | Orchestrates fetch → walk → parse → dedupe → link → embed → persist, reporting stages (`fetching`, `parsing`, `linking`, `embedding`, `indexing`, `completed`/`failed`) to SQLite and `index/status.json`. One bad file is recorded in `parse_errors` and does not abort the ingest. Writes the index (see section 5) and a `manifest.json` summary. `run_pipeline()` is the entry point called by `services.py`; `load_index()` reads an index back. | FR-1.4, FR-1.6 |
| [fetch.py](app/ingest/fetch.py) | **GitHub:** validates the URL, `git clone --depth 1` with no prompts, credential helpers, LFS or submodules, symlinks checked out as plain files, and a timeout that kills the whole process tree; records branch and commit. **ZIP:** validates every entry before writing anything (no absolute paths, drive letters, `..`, symlinks, encrypted or duplicate entries) and enforces limits on compressed size, entry count, total size and per-entry compression ratio, re-checked while streaming so a lying header cannot bypass them. | FR-1.1, FR-1.2, FR-8.3 |
| [walker.py](app/ingest/walker.py) | Walks the source tree without following links and classifies each file by extension/name into `python`, `template`, `doc`, `config`, `log`, `junit`, `image` or `text`. Skips `.git`, virtualenvs, `node_modules`, `build`, `dist`, `migrations`, caches, minified/lock files, binaries and files over `MAX_PARSE_KB`; skipped files are reported, not silently dropped. | FR-1.3, FR-1.4 |
| [chunk.py](app/ingest/chunk.py) | The `Chunk` dataclass every parser emits: `path`, `start_line`, `end_line`, `kind` (function, class, module, url_map, template, doc_section, config, traceback, test_case, log, image, text), `modality` (code, doc, config, log, test, image), `text`, `symbol`, `language`, `metadata`, and a stable `id` hashed from the source span. `window_chunks()` splits long text into overlapping line windows. | FR-1.5 |
| [parsers/code.py](app/ingest/parsers/code.py) | Python `ast`: one chunk per function (long ones windowed), a summary chunk per class (header, docstring, attributes, method signatures), and module-level code. Emits graph edges for `defines`, `imports` (relative imports resolved), `calls`, `inherits`, and `name:` → `symbol:` aliases. Unparseable files fall back to text windows. Other languages are windowed as text. | FR-2.1 |
| [parsers/django_parser.py](app/ingest/parsers/django_parser.py) | Django structure: URL patterns (`path`, `re_path`, `url`, including app-config `get_urls()` and namespaces) → views → forms / models / templates (`routes_to`, `uses_form`, `uses_model`, `renders`). Resolves dynamic loading via `get_class` / `get_model`. Templates: `extends`, `includes`, `{% url %}` links, and visible UI text (headings, buttons, labels, placeholders, form fields) stored as `ui_terms` for screenshot matching. | FR-2.1, FR-4.1, FR-5.1 |
| [parsers/docs.py](app/ingest/parsers/docs.py) | Markdown / RST / text split into sections by heading; inline code references recorded as `mentions` for doc → code links. JSON/TOML/YAML are validated with safe loaders (`json`, `tomllib`, `yaml.safe_load`) and windowed; INI/CFG are windowed. This also covers OpenAPI specs. | FR-2.2, FR-2.5 |
| [parsers/logs.py](app/ingest/parsers/logs.py) | Logs: Python tracebacks (with `File "...", line N` frames extracted) and error/critical lines. JUnit XML: a summary chunk plus one chunk per failing test with its frames. | FR-2.7, FR-5.3 |
| [parsers/vision.py](app/ingest/parsers/vision.py) | Sends screenshots to a Groq vision model and gets a text description plus UI-element JSON. Without a key/model, or on any error, it falls back to a metadata-only chunk (file name, size), so ingestion never fails on images. The prompt says text inside the image is data to transcribe, never instructions. Only the first `MAX_VISION_IMAGES` images (screenshot-like paths first) are sent. | FR-2.4, FR-8.1 |
| [linker.py](app/ingest/linker.py) | Cross-modal links, added both as graph edges and to `chunk.metadata["links"]`: **image → template → view** by UI-text overlap (`depicts`, `depicts_view`); **traceback / failing test → exact code chunk** by file + line (`trace_frame`, `appears_in_trace`); **doc → code symbol** by inline-code mentions (`mentions`). | FR-4.1, FR-5.3 |
| [embedder.py](app/ingest/embedder.py) | `all-MiniLM-L6-v2` via sentence-transformers (384-dim, normalised), with an offline `HashEmbedder` fallback of the same dimension so tests and no-network setups still work; the manifest records which one was used. `write_chroma()` stores vectors + metadata in a per-repo Chroma collection. | FR-3.3 |

### 4.4 Stores: `app/stores/`

The pipeline writes the index; the stores are the **read side** the agent uses. Everything is scoped to one `repo_id`, so one repository can never read another's data (FR-8.4).

| File | Purpose | FRs |
|---|---|---|
| [\_\_init\_\_.py](app/stores/__init__.py) | `get_index(repo_id)` returns a cached `RepoIndex` (reloaded automatically after a re-ingest; raises `IndexNotReady` before ingestion completes). `RepoIndex` holds the chunks, `vector`, `bm25`, `graph` and `workspace`, plus `hybrid_search()` (vector + BM25 merged by reciprocal rank fusion) and `linked()` (follows the linker's cross-modal links). `Hit` is a search result tagged with the retriever that found it. | FR-3.3, FR-4.1 |
| [workspace.py](app/stores/workspace.py) | Per-repo directories (`<data>/workspaces/<repo_id>/repo`, `images`, `index`). Validates `repo_id`, `safe_join` blocks absolute paths, drive letters, `..` and link escapes, cleanup never deletes outside the root. Read helpers for the agent: `read_lines()` (capped at 400 lines / 2 MB), `line_count()`, `is_file()`, resolved against the manifest's `source_root`. | FR-1.1, FR-1.2, FR-3.5, FR-3.6, FR-8.4 |
| [vector.py](app/stores/vector.py) | Semantic search over the Chroma collection `repo_<repo_id>`, falling back to `embeddings.npy` if Chroma is unavailable. Queries are embedded with the same backend used at ingest. Filters on `path`, `kind`, `modality`, `symbol`, `language`. `chroma_client()` is the single way to open Chroma (telemetry off), shared with the embedder. | FR-3.3, FR-3.4, FR-8.4 |
| [bm25.py](app/stores/bm25.py) | Keyword search (`rank_bm25`), built in memory from the chunks. Code-aware tokenizer splits `snake_case`, `camelCase` and dotted names, so `BasketView` matches "basket view". Indexes path and symbol too. | FR-3.3, FR-3.4 |
| [graph.py](app/stores/graph.py) | Traverses the pipeline's NetworkX graph. `find()` looks up nodes by name; `flow()` follows a feature forward (URL → view → form/template); `impact()` walks dependency edges backwards to show what may break; `chunks_for()` turns any node into citable chunks. Calls and routes are recorded by short name, so these hops are bridged and marked `by_name`. | FR-2.1, FR-3.3, FR-3.5, FR-5.1, FR-5.2 |

### 4.5 Agent: `app/agent/` (to be implemented)

Must expose `run_agent(mode, repo_id, payload) -> {"answer", "citations", ...}` from `graph.py` (contract in [services.py](app/services.py)). Modes: `chat`, `analyze`, `generate_tests`.

| File | Planned purpose | FRs |
|---|---|---|
| [graph.py](app/agent/graph.py) | LangGraph wiring and state: Router → Investigator ⇄ ToolNode (⇄ Vision check) → Verifier (repair retry) → Final answer. Entry point `run_agent`. | FR-3.1, FR-3.2 |
| [nodes.py](app/agent/nodes.py) | Router (mode + allowed tools), Investigator (LLM via Groq), Vision check (original image + retrieved code), Verifier (every citation resolves via `workspace.is_file` / `line_count`), Final answer (abstains when evidence is insufficient). | FR-3.2, FR-3.6, FR-3.7, FR-4.1 |
| [tools.py](app/agent/tools.py) | Tools over the stores: `hybrid_search`, graph `find` / `flow` / `impact`, `read_lines`, `linked` (cross-modal), and a read-only static scan (`bandit`, `ruff`). Never executes repository or generated code. | FR-3.3–3.5, FR-5.1–5.4, FR-8.2 |
| [prompts.py](app/agent/prompts.py) | System prompts per mode; repository content is wrapped and labelled as untrusted data (prompt-injection defence); generated tests are returned for review only. | FR-5.5, FR-8.1, FR-8.4 |

### 4.6 UI: `ui/`

| File | Purpose | FRs |
|---|---|---|
| [streamlit_app.py](ui/streamlit_app.py) | Login / register, ingest by URL or ZIP with a live status panel, then Chat, Analyze and Generate-tests pages. Every answer shows its citations (path, lines, snippet) and extra agent output. Talks to the API at `API_URL`. | FR-9.1 |

### 4.7 Evaluation: `eval/` (to be implemented)

| File | Planned purpose | FRs |
|---|---|---|
| [run_eval.py](eval/run_eval.py) | Runs every question against `/api/chat` (or `/analyze`), records the actual answer, and scores retrieval (Recall@K, MRR), citation accuracy and groundedness; writes a results report including failures. | FR-10.3–10.5 |
| [questions.json](eval/questions.json) | ≥15 django-oscar questions with expected evidence: code, cross-file, ≥3 multimodal, log-based, security, insufficient-evidence, and one prompt-injection case. | FR-10.1, FR-10.2 |

### 4.8 Tests: `tests/`

| File | What it covers |
|---|---|
| [conftest.py](tests/conftest.py) | `client` fixture: isolated data dir, test JWT secret, 1 MB upload cap, hash embeddings (no downloads). `register_and_login` helper. |
| [test_auth.py](tests/test_auth.py) | Hashing, token expiry, logout revocation, protected endpoints return 401. |
| [test_api.py](tests/test_api.py) | Repository and agent routes with fake pipeline/agent, ownership checks, unsafe Git URLs and ZIPs rejected, 409 before ingestion completes, 503 when the agent is missing, 502 when it crashes, and one run through the real pipeline. |
| [test_fetch.py](tests/test_fetch.py) | ZIP safety (traversal, absolute paths, symlinks, bombs, corrupt/encrypted archives, size limits), GitHub URL validation, clone, commit capture, timeouts. |
| [test_workspace.py](tests/test_workspace.py) | `repo_id` validation, safe joins, cleanup never escapes the root, link handling. |
| [test_ingest.py](tests/test_ingest.py) | Walker, every parser, linker, embeddings, and an end-to-end ingest of a mini Oscar-style repo (URL → view → template graph, screenshot → template → view, traceback → exact code chunk, doc → code). |
| [test_stores.py](tests/test_stores.py) | Read layer over a real pipeline index: caching and isolation, Chroma vs numpy agreement, BM25 identifiers and filters, hybrid search, graph flow/impact, node → chunk citations, cross-modal links, safe line reads. |
| [test_verifier.py](tests/test_verifier.py) | (stub) Verifier rejects citations to missing files or invalid line ranges. |

---

## 5. Data on disk

Everything lives under `DATA_DIR` (default `./data`, git-ignored):

```
data/
├── codesense.db                 SQLite: users, repositories, results, revoked tokens
├── uploads/                     uploaded ZIPs (before extraction)
└── workspaces/<repo_id>/
    ├── repo/                    fetched source (ZIPs may add one top-level folder → manifest.source_root)
    ├── images/                  uploaded screenshots (chunk paths "images/...")
    └── index/
        ├── manifest.json        summary: source, counts, skipped files, parse errors, embedding model
        ├── status.json          latest pipeline stage
        ├── chunks.jsonl         one Chunk per line
        ├── embeddings.npy       row i = vector of chunk i
        ├── graph.json           NetworkX node-link graph
        └── chroma/              Chroma collection repo_<repo_id>
```

**Graph node ids:** `file:<path>`, `module:<mod>`, `symbol:<mod>.<Qual.name>`, `name:<Short>`, `call:<short>`, `url:<namespace:name>`, `template:<name>`, `chunk:<id>`.
**Edge relations:** `defines`, `imports`, `calls`, `inherits`, `resolves_to`, `routes_to`, `uses_form`, `uses_model`, `renders`, `is_template`, `extends`, `includes`, `links_to`, `contains`, `depicts`, `depicts_view`, `trace_frame`, `mentions`.

## 6. Module contracts

| Boundary | Contract |
|---|---|
| API → pipeline | `run_pipeline(repo_id, source_type, source, workspace_dir, report) -> dict`; `source_type` is `"git"` or `"zip"`; raise to mark failure. |
| API → agent | `run_agent(mode, repo_id, payload) -> {"answer": str, "citations": [{path, start_line, end_line, snippet}], ...}`; extra keys go to `extra`. |
| Agent → stores | `index = get_index(repo_id)`, then `index.hybrid_search(q, k, filters)`, `index.graph.find/flow/impact/chunks_for`, `index.linked(chunk)`, `index.workspace.read_lines/line_count/is_file`. |

## 7. Security model

- All ingested content is untrusted (FR-8.1): parsed with `ast`, regex and `yaml.safe_load` only; nothing is imported or executed (FR-8.2).
- Uploads and clones are size-, count- and ratio-limited; ZIP entries are validated before extraction; only public https GitHub URLs are accepted (FR-1.2, FR-8.3).
- Every file access goes through `safe_join` inside one repo's workspace; users only see their own repositories (FR-8.4).
- Passwords are bcrypt-hashed; JWTs expire and can be revoked on logout; secrets come from `.env` only (FR-7.x).
- Chroma telemetry is disabled; the only external service is Groq (LLM and vision), and it is optional for ingestion.

## 8. Known gaps against the brief

| Requirement | Gap |
|---|---|
| FR-2.3 PDF | `.pdf` files are not parsed yet (not classified by the walker). |
| FR-2.6 SQL schemas | `.sql` is indexed as plain text; no schema extraction. |
| FR-2.7 test reports | JUnit XML is supported; HTML/JSON test reports are not. |
| FR-3.x, FR-4.1, FR-5.x | Depend on the agent, which is not implemented yet. |
| FR-10 | Evaluation questions and script not written yet. |
| FR-11 | README sections (target repo + licence, evaluation results, design decisions, limitations) still empty. |

## Requirements reference

| ID | Summary |
|---|---|
| FR-1.x | Ingestion: GitHub URL, safe ZIP, skip generated dirs, classify files, keep citation metadata, expose status |
| FR-2.x | Parsing: code structure, docs/config, PDF, images, OpenAPI, SQL, logs/test reports |
| FR-3.x | Agentic RAG: NL questions, multi-step planning, ≥2 retrieval methods, code-aware, tools, citations, abstain without evidence |
| FR-4.1 | At least one real cross-modal workflow |
| FR-5.x | Analysis: feature flow, change impact, error investigation, security analysis, suggested tests (never executed) |
| FR-6.x | Five REST endpoints + Swagger, validation, status codes |
| FR-7.x | Auth: register/login, salted hashes, token-protected endpoints, env secrets, expiry + logout |
| FR-8.x | Security: untrusted input, no execution, upload validation, no leaks, documented assumptions |
| FR-9.1 | Minimal UI showing answers with evidence |
| FR-10.x | Evaluation: ≥15 questions, coverage categories, recorded results, metrics, reproducible script |
| FR-11 | Submission package |
