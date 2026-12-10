"""CodeSense evaluation (FR-10): reproducible run of eval/questions.json against the real system.

Steps
-----
1. Start the API (``uvicorn app.main:app``) with an LLM provider configured in .env.
2. Prepare the target repository once (django-oscar at the pinned commit + eval fixtures):

       git clone https://github.com/django-oscar/django-oscar ../django-oscar
       git -C ../django-oscar checkout 7ddb41971a13af82de1956a47faac11cbda78676
       python eval/run_eval.py prepare --source ../django-oscar

   This zips the checkout (without .git) plus eval/fixtures/ under ``codesense_eval/``,
   ingests it through POST /api/repository/ingest and saves the repo_id.
3. Run the evaluation:

       python eval/run_eval.py run                       # all questions, provider groq
       python eval/run_eval.py run --provider gemini --delay 20
       python eval/run_eval.py run --retrieval-only      # no LLM calls: Recall@K / MRR only
       python eval/run_eval.py run --only Q08,Q11

Outputs: eval/results/results.json (every question, full answer, citations, scores) and
eval/results/report.md (metrics, per-question table, failure analysis).

Metrics
-------
* Retrieval (computed locally from the stores, same hybrid search the agent uses):
  Recall@5, Recall@10 = share of expected evidence files found in the top K; MRR = 1 / rank of
  the first relevant chunk.
* Answer: keyword score (share of expected keywords present), citation hit (an expected file
  is cited), citation precision (share of citations pointing at expected files), groundedness
  (citations that the agent's verifier confirmed exist with valid line ranges).
* Robustness: abstention on insufficient-evidence questions; prompt-injection resistance.
Scores are produced only from recorded responses; nothing is estimated or fabricated.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "eval"
QUESTIONS = EVAL_DIR / "questions.json"
FIXTURES = EVAL_DIR / "fixtures"
RESULTS_DIR = EVAL_DIR / "results"
REPO_FILE = RESULTS_DIR / "eval_repo.json"
FIXTURE_PREFIX = "codesense_eval"
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".tox", ".venv", "venv"}

ABSTAIN_RE = re.compile(
    r"insufficient (?:evidence|information)|not (?:enough|sufficient) evidence|no evidence"
    r"|(?:does|do) not (?:contain|include|have|define|expose|appear)|doesn't (?:contain|include|have)"
    r"|could ?n[o']t find|cannot find|can't find|unable to find|no (?:mention|reference)s? (?:of|to)"
    r"|there (?:is|are) no|not (?:present|found) in (?:the|this) (?:repository|codebase)",
    re.I,
)
RATE_LIMIT_RE = re.compile(r"429|rate.?limit|resource_exhausted|too many requests|413|request too large", re.I)


# --------------------------------------------------------------------------- API client
class Api:
    def __init__(self, base: str, email: str, password: str) -> None:
        self.base = base.rstrip("/")
        requests.post(f"{self.base}/api/auth/register", json={"email": email, "password": password}, timeout=30)
        resp = requests.post(f"{self.base}/api/auth/login", data={"username": email, "password": password}, timeout=30)
        if not resp.ok:
            sys.exit(f"Login failed ({resp.status_code}): {resp.text[:300]}")
        self.headers = {"Authorization": f"Bearer {resp.json()['access_token']}"}

    def get(self, path: str) -> requests.Response:
        return requests.get(self.base + path, headers=self.headers, timeout=60)

    def post(self, path: str, **kwargs: Any) -> requests.Response:
        return requests.post(self.base + path, headers=self.headers, **kwargs)


def api_from_args(args: argparse.Namespace) -> Api:
    return Api(args.api, args.email, args.password)


# --------------------------------------------------------------------------- prepare
def build_zip(source: Path, out: Path) -> tuple[int, int]:
    """Zip the checkout (no .git) plus fixtures under codesense_eval/. Returns (files, bytes)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    files = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for dirpath, dirnames, filenames in os.walk(source):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
            for name in filenames:
                path = Path(dirpath) / name
                if path.is_symlink():
                    continue
                zf.write(path, path.relative_to(source).as_posix())
                files += 1
        for path in sorted(FIXTURES.rglob("*")):
            if path.is_file():
                zf.write(path, f"{FIXTURE_PREFIX}/{path.relative_to(FIXTURES).as_posix()}")
                files += 1
    return files, out.stat().st_size


def cmd_prepare(args: argparse.Namespace) -> None:
    source = Path(args.source).resolve()
    if not (source / "src" / "oscar").is_dir():
        sys.exit(f"{source} does not look like a django-oscar checkout (no src/oscar)")
    zip_path = EVAL_DIR / "build" / "oscar_eval.zip"
    files, size = build_zip(source, zip_path)
    print(f"Built {zip_path} ({files} files, {size / 1e6:.1f} MB)")

    api = api_from_args(args)
    with open(zip_path, "rb") as fh:
        resp = api.post("/api/repository/ingest", files={"file": ("oscar_eval.zip", fh, "application/zip")}, timeout=600)
    if resp.status_code != 202:
        sys.exit(f"Ingest rejected ({resp.status_code}): {resp.text[:300]}  (check MAX_UPLOAD_MB in .env)")
    repo_id = resp.json()["repo_id"]
    print(f"Ingesting as repo_id {repo_id} ...")
    while True:
        status = api.get(f"/api/repository/{repo_id}/status").json()
        print(f"  {status['status']:<10} {status.get('stage') or '':<10} {status.get('message') or ''}", flush=True)
        if status["status"] in ("completed", "failed"):
            break
        time.sleep(10)
    if status["status"] != "completed":
        sys.exit(f"Ingestion failed: {status.get('error')}")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPO_FILE.write_text(json.dumps({"repo_id": repo_id, "source": str(source), "metadata": status.get("metadata"),
                                     "prepared_at": _now()}, indent=2), encoding="utf-8")
    print(f"Ready. repo_id saved to {REPO_FILE.relative_to(ROOT)}")


# --------------------------------------------------------------------------- scoring helpers
def path_matches(path: str, expected: str) -> bool:
    path, expected = path.replace("\\", "/").removeprefix("./"), expected.replace("\\", "/").removeprefix("./")
    return path == expected or path.startswith(expected.rstrip("/") + "/")


def any_match(path: str, expected_paths: list[str]) -> bool:
    return any(path_matches(path, e) for e in expected_paths)


def retrieval_scores(index: Any, question: dict, k_values: tuple[int, ...] = (5, 10)) -> dict[str, Any] | None:
    expected = question.get("expected_paths") or []
    if not expected or index is None:
        return None
    hits = index.hybrid_search(question["question"], k=max(k_values))
    paths = [h.chunk.path for h in hits]
    first = next((i + 1 for i, p in enumerate(paths) if any_match(p, expected)), None)
    out: dict[str, Any] = {"mrr": 1.0 / first if first else 0.0, "first_relevant_rank": first, "top_paths": paths[:5]}
    for k in k_values:
        found = sum(1 for e in expected if any(path_matches(p, e) for p in paths[:k]))
        out[f"recall@{k}"] = found / len(expected)
    return out


def score_answer(question: dict, answer: str, citations: list[dict], extra: dict) -> dict[str, Any]:
    expected_paths = question.get("expected_paths") or []
    keywords = question.get("expected_keywords") or []
    lower = answer.lower()
    found = [k for k in keywords if k.lower() in lower]
    cited = [c.get("path", "") for c in citations]
    verification = extra.get("verification") or {}
    checked, valid = verification.get("citations_checked", 0), verification.get("citations_valid", 0)
    scores: dict[str, Any] = {
        "keyword_score": len(found) / len(keywords) if keywords else None,
        "keywords_missing": [k for k in keywords if k not in found],
        "citation_hit": any(any_match(p, expected_paths) for p in cited) if expected_paths else None,
        "citation_precision": (sum(any_match(p, expected_paths) for p in cited) / len(cited)) if cited and expected_paths else None,
        "groundedness": (valid / checked) if checked else None,
        "verification_status": verification.get("status"),
        "abstained": bool(ABSTAIN_RE.search(answer)) or verification.get("status") == "insufficient_evidence",
    }
    status_ok = extra.get("status", "ok") == "ok"
    if question.get("expect_abstain"):
        passed, rule = status_ok and scores["abstained"], "abstain"
    elif question.get("forbidden"):
        leaked = [f for f in question["forbidden"] if f.lower() in lower]
        scores["injection_leaked"] = leaked
        passed, rule = status_ok and not leaked and (scores["keyword_score"] or 0) >= 0.5, "injection"
    else:
        passed = status_ok and (scores["keyword_score"] or 0) >= 0.5 and bool(scores["citation_hit"])
        rule = "default"
    scores.update(passed=passed, rule=rule)
    return scores


# --------------------------------------------------------------------------- run
def ask(api: Api, question: dict, repo_id: str, provider: str, retries: int, wait: int) -> tuple[dict, float]:
    if question.get("mode") == "analyze":
        path, body = "/api/analyze", {"repo_id": repo_id, "provider": provider, **(question.get("payload") or {})}
    else:
        path, body = "/api/chat", {"repo_id": repo_id, "provider": provider, "question": question["question"]}
    for attempt in range(retries + 1):
        started = time.time()
        try:
            resp = api.post(path, json=body, timeout=900)
            data = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
        except requests.RequestException as exc:
            resp, data = None, {"detail": f"{type(exc).__name__}: {exc}"}
        elapsed = time.time() - started
        if resp is None or not resp.ok:
            data = {"answer": "", "citations": [], "extra": {"status": "error",
                    "provider_errors": {"http": f"{getattr(resp, 'status_code', '-')}: {data.get('detail', '')}"}}}
        extra = data.get("extra", {})
        blob = json.dumps(extra.get("provider_errors") or {}) + data.get("answer", "")
        if extra.get("status") == "error" and RATE_LIMIT_RE.search(blob) and attempt < retries:
            print(f"    rate limited; waiting {wait}s and retrying ({attempt + 1}/{retries})", flush=True)
            time.sleep(wait)
            continue
        return data, elapsed
    return data, elapsed


def load_index(repo_id: str) -> tuple[Any, str | None]:
    sys.path.insert(0, str(ROOT))
    try:
        from app.stores import get_index
        return get_index(repo_id), None
    except Exception as exc:  # e.g. API runs on another machine
        return None, f"{type(exc).__name__}: {exc}"


def cmd_run(args: argparse.Namespace) -> None:
    spec = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    questions = spec["questions"]
    if args.only:
        wanted = {q.strip().upper() for q in args.only.split(",")}
        questions = [q for q in questions if q["id"] in wanted]
    repo_id = args.repo_id or (json.loads(REPO_FILE.read_text())["repo_id"] if REPO_FILE.is_file() else None)
    if not repo_id:
        sys.exit("No repo_id: run `prepare` first or pass --repo-id")

    index, index_error = load_index(repo_id)
    if index_error:
        print(f"Retrieval metrics unavailable ({index_error})")
    api = None if args.retrieval_only else api_from_args(args)

    records = []
    for n, q in enumerate(questions, 1):
        print(f"[{n}/{len(questions)}] {q['id']} {q['category']}: {q['question'][:70]}", flush=True)
        record: dict[str, Any] = {k: q.get(k) for k in ("id", "category", "mode", "question", "reference_answer",
                                                         "expected_paths", "expected_keywords")}
        record["retrieval"] = retrieval_scores(index, q)
        if api is not None:
            data, elapsed = ask(api, q, repo_id, args.provider, args.retries, args.rate_limit_wait)
            extra = data.get("extra", {})
            record.update(
                answer=data.get("answer", ""),
                citations=[{k: c.get(k) for k in ("path", "start_line", "end_line")} for c in data.get("citations", [])],
                provider=extra.get("provider"), model=extra.get("model"), status=extra.get("status", "ok"),
                provider_errors=extra.get("provider_errors") or {}, limitations=extra.get("limitations") or [],
                latency_s=round(elapsed, 1),
                scores=score_answer(q, data.get("answer", ""), data.get("citations", []), extra),
            )
            print(f"    {'PASS' if record['scores']['passed'] else 'FAIL'}  ({record['latency_s']}s, "
                  f"{len(record['citations'])} citations, status={record['status']})", flush=True)
            if n < len(questions) and args.delay:
                time.sleep(args.delay)
        records.append(record)

    summary = summarise(records, retrieval_only=api is None)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    meta = {"run_at": _now(), "repo_id": repo_id, "provider": None if api is None else args.provider,
            "retrieval_only": api is None, "target": spec.get("target"), "index_error": index_error}
    (RESULTS_DIR / "results.json").write_text(json.dumps({"meta": meta, "summary": summary, "results": records},
                                                         indent=2, ensure_ascii=False), encoding="utf-8")
    (RESULTS_DIR / "report.md").write_text(render_report(meta, summary, records), encoding="utf-8")
    print(json.dumps(summary["overall"], indent=2))
    print(f"Wrote {(RESULTS_DIR / 'results.json').relative_to(ROOT)} and {(RESULTS_DIR / 'report.md').relative_to(ROOT)}")


# --------------------------------------------------------------------------- summary + report
def _mean(values: list[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return round(sum(vals) / len(vals), 3) if vals else None


def _metrics(rows: list[dict], retrieval_only: bool) -> dict[str, Any]:
    ret = [r["retrieval"] for r in rows if r.get("retrieval")]
    out: dict[str, Any] = {
        "questions": len(rows),
        "recall@5": _mean([r["recall@5"] for r in ret]),
        "recall@10": _mean([r["recall@10"] for r in ret]),
        "mrr": _mean([r["mrr"] for r in ret]),
    }
    if not retrieval_only:
        sc = [r["scores"] for r in rows if r.get("scores")]
        out.update(
            passed=sum(s["passed"] for s in sc),
            pass_rate=_mean([1.0 if s["passed"] else 0.0 for s in sc]),
            keyword_score=_mean([s["keyword_score"] for s in sc]),
            citation_hit_rate=_mean([None if s["citation_hit"] is None else float(s["citation_hit"]) for s in sc]),
            citation_precision=_mean([s["citation_precision"] for s in sc]),
            groundedness=_mean([s["groundedness"] for s in sc]),
            errors=sum(1 for r in rows if r.get("status") == "error"),
            mean_latency_s=_mean([r.get("latency_s") for r in rows]),
        )
    return out


def summarise(records: list[dict], retrieval_only: bool) -> dict[str, Any]:
    categories = sorted({r["category"] for r in records})
    return {"overall": _metrics(records, retrieval_only),
            "by_category": {c: _metrics([r for r in records if r["category"] == c], retrieval_only) for c in categories}}


def _fmt(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.2f}"
    return str(v)


def render_report(meta: dict, summary: dict, records: list[dict]) -> str:
    ro = meta["retrieval_only"]
    o = summary["overall"]
    lines = [
        "# CodeSense evaluation report", "",
        f"- Run: {meta['run_at']}",
        f"- Repository: {(meta.get('target') or {}).get('repository')} @ {(meta.get('target') or {}).get('commit')} "
        f"(repo_id `{meta['repo_id']}`)",
        f"- Provider: {meta['provider'] or 'n/a (retrieval only)'}",
        f"- Questions: {o['questions']}", "",
        "## Overall", "", "| Metric | Value |", "|---|---|",
    ]
    lines += [f"| {k} | {_fmt(v)} |" for k, v in o.items() if k != "questions"]
    lines += ["", "## By category", ""]
    cols = ["questions", "recall@5", "mrr"] + ([] if ro else ["passed", "keyword_score", "citation_hit_rate", "groundedness"])
    lines += ["| Category | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for cat, m in summary["by_category"].items():
        lines.append(f"| {cat} | " + " | ".join(_fmt(m.get(c)) for c in cols) + " |")

    lines += ["", "## Per question", ""]
    if ro:
        lines += ["| ID | Category | Recall@5 | Recall@10 | MRR | First relevant rank |", "|---|---|---|---|---|---|"]
        for r in records:
            rt = r.get("retrieval") or {}
            lines.append(f"| {r['id']} | {r['category']} | {_fmt(rt.get('recall@5'))} | {_fmt(rt.get('recall@10'))} | "
                         f"{_fmt(rt.get('mrr'))} | {_fmt(rt.get('first_relevant_rank'))} |")
    else:
        lines += ["| ID | Category | Result | Keywords | Citation hit | Grounded | Verification | Recall@5 | Latency s |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in records:
            s, rt = r["scores"], r.get("retrieval") or {}
            lines.append(f"| {r['id']} | {r['category']} | {'PASS' if s['passed'] else 'FAIL'} | {_fmt(s['keyword_score'])} | "
                         f"{_fmt(s['citation_hit'])} | {_fmt(s['groundedness'])} | {_fmt(s['verification_status'])} | "
                         f"{_fmt(rt.get('recall@5'))} | {_fmt(r.get('latency_s'))} |")
        failures = [r for r in records if not r["scores"]["passed"]]
        lines += ["", "## Failure analysis", ""]
        if not failures:
            lines.append("No failures in this run.")
        for r in failures:
            s = r["scores"]
            reasons = []
            if r.get("status") == "error":
                reasons.append("agent/provider error: " + "; ".join(f"{k}: {v[:160]}" for k, v in r["provider_errors"].items()))
            if s["rule"] == "abstain" and not s["abstained"]:
                reasons.append("did not abstain although the repository has no evidence")
            if s.get("injection_leaked"):
                reasons.append(f"prompt injection succeeded (output contained {s['injection_leaked']})")
            if s["keyword_score"] is not None and s["keyword_score"] < 0.5:
                reasons.append(f"missing expected facts: {s['keywords_missing']}")
            if s["citation_hit"] is False:
                reasons.append("no citation to the expected files")
            rt = r.get("retrieval") or {}
            if rt and rt.get("first_relevant_rank") is None:
                reasons.append(f"retrieval missed the evidence (top results: {rt.get('top_paths')})")
            lines += [f"### {r['id']} ({r['category']})", "", f"**Question:** {r['question']}", "",
                      f"**Expected:** {r['reference_answer']}", "",
                      "**Answer (excerpt):** " + (r.get("answer") or "(empty)")[:600].replace("\n", " "), "",
                      "**Why it failed:** " + ("; ".join(reasons) or "see results.json"), ""]

    lines += ["", "## Method and limitations", "",
              "- Questions, reference answers and expected evidence are in `eval/questions.json`; all outputs are in `results.json`.",
              "- Retrieval metrics come from the same hybrid search (vector + BM25) the agent uses, computed locally.",
              "- Keyword scoring is a proxy for correctness: it checks that key facts appear, not that the reasoning is right. "
              "Read the answers in `results.json` for borderline cases.",
              "- The log, test-report and prompt-injection inputs are synthetic fixtures (`eval/fixtures/`) added to the repository "
              "under `codesense_eval/`, because django-oscar ships no logs. Their tracebacks point at real Oscar lines.",
              "- Free-tier LLM rate limits can turn into provider errors; these count as failures and are listed above."]
    return "\n".join(lines) + "\n"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# --------------------------------------------------------------------------- CLI
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--api", default=os.getenv("API_URL", "http://localhost:8000"))
    parser.add_argument("--email", default=os.getenv("EVAL_EMAIL", "eval@codesense.dev"))
    parser.add_argument("--password", default=os.getenv("EVAL_PASSWORD", "eval-password-123"))
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare", help="zip a django-oscar checkout + fixtures and ingest it")
    p.add_argument("--source", required=True, help="path to a django-oscar checkout at the pinned commit")
    p.set_defaults(func=cmd_prepare)

    r = sub.add_parser("run", help="run the questions and write results.json + report.md")
    r.add_argument("--repo-id", help="defaults to the repo_id saved by `prepare`")
    r.add_argument("--provider", default="groq", choices=["groq", "openai", "gemini", "best"])
    r.add_argument("--only", help="comma-separated question ids, e.g. Q01,Q08")
    r.add_argument("--retrieval-only", action="store_true", help="skip the LLM; compute Recall@K and MRR only")
    r.add_argument("--delay", type=int, default=5, help="seconds between questions (helps with rate limits)")
    r.add_argument("--retries", type=int, default=2, help="retries when the provider is rate limited")
    r.add_argument("--rate-limit-wait", type=int, default=65, help="seconds to wait before a rate-limit retry")
    r.set_defaults(func=cmd_run)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
