# CodeSense Architecture

CodeSense ingests a code repository (plus its docs, configs, logs, tests and UI screenshots), indexes it into several embedded stores, and answers questions about it through a LangGraph agent whose answers carry verified citations.

## System diagram

```mermaid
flowchart TD
    subgraph CLIENT["Clients"]
        UI["Streamlit UI<br/>login, ingest, chat, analyze, tests"]
        EVAL["Eval script<br/>eval/run_eval.py"]
    end

    subgraph API["FastAPI service"]
        AUTH["JWT auth<br/>bcrypt + python-jose"]
        R1["POST /api/repository/ingest"]
        R2["GET /api/repository/.../status"]
        R3["POST /api/chat"]
        R4["POST /api/analyze"]
        R5["POST /api/generate-tests"]
    end

    subgraph INGEST["Ingestion pipeline (background task)"]
        FETCH["Fetch<br/>git clone --depth 1 or safe ZIP extract"]
        WALK["Walk and classify<br/>skip .git, venv, build, migrations"]
        PCODE["Code parser<br/>Python ast: functions, classes, imports, calls"]
        PDJ["Django parser<br/>URL to view to form to template"]
        PDOC["Docs and config parser<br/>md, rst, yaml, json, toml"]
        PLOG["Log and test parser<br/>tracebacks, JUnit XML"]
        PIMG["Vision model<br/>screenshot to text + UI element JSON"]
        CHUNK["Chunks<br/>path, lines, kind, modality, text"]
        LINK["Cross-modal linker<br/>UI element to view or template"]
        EMB["Embedder<br/>all-MiniLM-L6-v2"]
    end

    subgraph STORES["Embedded stores (one set per repo_id)"]
        FILES[("Workspace files<br/>cloned repo, images")]
        CHROMA[("ChromaDB<br/>vectors + metadata")]
        BM25[("BM25 index<br/>rank_bm25")]
        CGRAPH[("Code graph<br/>NetworkX")]
        SQL[("SQLite<br/>users, status, results")]
    end

    subgraph AGENT["LangGraph agent"]
        ROUTER["Router<br/>picks mode and allowed tools"]
        INV["Investigator LLM<br/>Qwen 27B via Groq"]
        TOOLS["ToolNode<br/>search, graph, read, image, scan"]
        VISION["Vision check<br/>original image + retrieved code"]
        SCAN["Static scan<br/>bandit, ruff (read-only)"]
        VER["Verifier<br/>citations resolve, line ranges valid"]
        ANSWER["Final answer<br/>with verified citations"]
    end

    %% Clients to API
    UI --> AUTH
    EVAL --> R3
    AUTH --> R1
    AUTH --> R2
    AUTH --> R3
    AUTH --> R4
    AUTH --> R5

    %% Ingestion flow
    R1 --> FETCH
    FETCH --> WALK
    WALK --> PCODE
    WALK --> PDJ
    WALK --> PDOC
    WALK --> PLOG
    WALK --> PIMG
    PCODE --> CHUNK
    PDJ --> CHUNK
    PDOC --> CHUNK
    PLOG --> CHUNK
    PIMG --> CHUNK
    CHUNK --> LINK
    LINK --> EMB

    %% Writes to stores
    FETCH --> FILES
    EMB --> CHROMA
    CHUNK --> BM25
    PCODE --> CGRAPH
    PDJ --> CGRAPH
    INGEST -->|"status updates"| SQL
    R2 --> SQL

    %% Agent flow
    R3 --> ROUTER
    R4 --> ROUTER
    R5 --> ROUTER
    ROUTER --> INV
    INV -->|"tool calls"| TOOLS
    TOOLS -->|"results"| INV
    TOOLS --> CHROMA
    TOOLS --> BM25
    TOOLS --> CGRAPH
    TOOLS --> FILES
    TOOLS --> SCAN
    INV --> VISION
    VISION --> INV
    INV --> VER
    VER -->|"repair retry"| INV
    VER --> ANSWER
    ANSWER --> SQL
    ANSWER --> UI
```

## Components

### Clients

| Component | Role |
|---|---|
| Streamlit UI | Login, repository ingestion, chat, analysis and test generation screens. |
| Eval script (`eval/run_eval.py`) | Sends a fixed question set to `/api/chat` and scores the answers. |

### FastAPI service

All endpoints except login sit behind JWT auth (passwords hashed with bcrypt, tokens issued and checked with python-jose).

| Endpoint | Purpose |
|---|---|
| `POST /api/repository/ingest` | Accepts a Git URL or ZIP upload and starts ingestion as a background task. Returns a `repo_id`. |
| `GET /api/repository/{repo_id}/status` | Reports ingestion progress from SQLite. |
| `POST /api/chat` | Question answering over an ingested repository. |
| `POST /api/analyze` | Code analysis (quality, security, structure) with static-scan support. |
| `POST /api/generate-tests` | Generates tests for a target file, function or class. |

### Ingestion pipeline

Runs as a background task so the ingest request returns immediately.

1. **Fetch**: `git clone --depth 1` for URLs; for ZIPs, a safe extract that rejects path traversal and oversized archives. Files are written to the per-repo workspace.
2. **Walk and classify**: skips `.git`, virtualenvs, build output and migrations, and routes each file to a parser by type.
3. **Parsers**
   - **Code parser**: Python `ast` extracts functions, classes, imports and call sites.
   - **Django parser**: links URL patterns to views, forms and templates.
   - **Docs and config parser**: Markdown, reStructuredText, YAML, JSON, TOML.
   - **Log and test parser**: tracebacks and JUnit XML results.
   - **Vision model**: turns screenshots into a text description plus JSON of UI elements.
4. **Chunks**: every parser emits chunks with `path`, line range, `kind`, `modality` and `text`.
5. **Cross-modal linker**: connects UI elements found in screenshots to the views or templates that render them.
6. **Embedder**: `all-MiniLM-L6-v2` sentence embeddings, written to ChromaDB.

Progress and failures are written to SQLite as status updates.

### Stores

One set of stores per `repo_id`, all embedded (no external services).

| Store | Contents | Written by |
|---|---|---|
| Workspace files | Cloned repo and images | Fetch |
| ChromaDB | Chunk vectors and metadata | Embedder |
| BM25 index (`rank_bm25`) | Keyword index over chunks | Chunk stage |
| Code graph (NetworkX) | Call, import and Django URL→view→template edges | Code and Django parsers |
| SQLite | Users, ingestion status, saved results | Ingestion, API, agent |

### LangGraph agent

Shared by `/chat`, `/analyze` and `/generate-tests`.

1. **Router**: picks the mode for the request and the set of tools the investigator may use.
2. **Investigator LLM** (Qwen 27B via Groq): plans and calls tools in a loop.
3. **ToolNode**: hybrid search (ChromaDB + BM25), code-graph traversal, file reads, image lookup, and static scan.
4. **Static scan**: `bandit` and `ruff`, run read-only against the workspace.
5. **Vision check**: re-examines the original screenshot alongside the retrieved code when a question involves the UI.
6. **Verifier**: checks that every citation points to a real file and a valid line range. On failure it sends the draft back to the investigator for a repair retry.
7. **Final answer**: returned to the UI with verified citations and stored in SQLite.

## Code map

Each diagram node maps to one module. Folders mirror the diagram subgraphs.

```
app/
  main.py                FastAPI service (app, router mounting, Swagger)
  config.py              env settings (secrets never hardcoded)
  db.py                  SQL store (users, status, results)
  schemas.py             request/response validation
  auth.py                AUTH (bcrypt + python-jose, register/login/logout)
  routes/
    repository.py        R1 ingest, R2 status
    agent.py             R3 chat, R4 analyze, R5 generate-tests
  ingest/
    pipeline.py          background task orchestrating INGEST + status updates
    fetch.py             FETCH (git clone / safe ZIP extract)
    walker.py            WALK
    chunk.py             CHUNK model
    linker.py            LINK
    embedder.py          EMB
    parsers/
      code.py            PCODE
      django_parser.py   PDJ
      docs.py            PDOC
      logs.py            PLOG
      vision.py          PIMG
  stores/
    workspace.py         FILES
    vector.py            CHROMA
    bm25.py              BM25
    graph.py             CGRAPH
  agent/
    graph.py             LangGraph wiring of the AGENT subgraph
    nodes.py             ROUTER, INV, VISION, VER, ANSWER
    tools.py             TOOLS + SCAN
    prompts.py           per-mode system prompts
ui/streamlit_app.py      UI
eval/run_eval.py         EVAL (+ questions.json, 15+ questions)
tests/                   fetch safety, auth, verifier
```

## Request flows

**Ingest**: UI → auth → `POST /ingest` → background pipeline → stores; UI polls `GET /status`.

**Chat / analyze / generate tests**: UI → auth → endpoint → router → investigator ⇄ tools (⇄ vision check) → verifier (repair loop if needed) → answer → SQLite + UI.
