"""CodeSense Streamlit UI: login/register, ingest a repository, chat, analyze, generate tests.

Run:  streamlit run ui/streamlit_app.py   (API must be running; base URL from API_URL, default localhost:8000)
"""
import os
import time

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
TIMEOUT = 300  # agent calls can be slow

st.set_page_config(page_title="CodeSense", page_icon="🔎", layout="wide")


# ---------------------------------------------------------------- API helpers

def api(method: str, path: str, **kwargs) -> requests.Response | None:
    headers = kwargs.pop("headers", {})
    if token := st.session_state.get("token"):
        headers["Authorization"] = f"Bearer {token}"
    try:
        resp = requests.request(method, f"{API_URL}{path}", headers=headers, timeout=TIMEOUT, **kwargs)
    except requests.RequestException as exc:
        st.error(f"Cannot reach the API at {API_URL}: {exc}")
        return None
    if resp.status_code == 401 and st.session_state.get("token"):
        st.session_state.clear()
        st.warning("Your session expired. Please log in again.")
        st.rerun()
    return resp


def error_text(resp: requests.Response) -> str:
    try:
        detail = resp.json().get("detail", resp.text)
    except ValueError:
        return resp.text or f"HTTP {resp.status_code}"
    if isinstance(detail, list):  # FastAPI validation errors
        return "; ".join(f"{'.'.join(map(str, d.get('loc', [])[1:]))}: {d.get('msg')}" for d in detail)
    return str(detail)


def show_citations(citations: list[dict]) -> None:
    if not citations:
        return
    with st.expander(f"Citations ({len(citations)})"):
        for c in citations:
            lines = ""
            if c.get("start_line"):
                lines = f":{c['start_line']}" + (f"-{c['end_line']}" if c.get("end_line") else "")
            st.markdown(f"**`{c['path']}{lines}`**")
            if c.get("snippet"):
                st.code(c["snippet"])


def show_extra(extra: dict) -> None:
    for key, value in (extra or {}).items():
        with st.expander(key.replace("_", " ").title()):
            if isinstance(value, str):
                st.code(value) if "\n" in value else st.write(value)
            else:
                st.json(value)


# ---------------------------------------------------------------- login screen

def login_screen() -> None:
    st.title("🔎 CodeSense")
    st.caption("Ask questions about any repository, with verified citations.")
    login_tab, register_tab = st.tabs(["Log in", "Register"])

    with login_tab, st.form("login"):
        email = st.text_input("Email")
        password = st.text_input("Password", type="password")
        if st.form_submit_button("Log in", type="primary"):
            resp = api("POST", "/api/auth/login", data={"username": email, "password": password})
            if resp is not None and resp.ok:
                st.session_state.token = resp.json()["access_token"]
                st.session_state.email = email.strip().lower()
                st.rerun()
            elif resp is not None:
                st.error(error_text(resp))

    with register_tab, st.form("register"):
        email = st.text_input("Email", key="reg_email")
        password = st.text_input("Password (min 8 characters)", type="password", key="reg_pw")
        confirm = st.text_input("Confirm password", type="password", key="reg_pw2")
        if st.form_submit_button("Create account"):
            if password != confirm:
                st.error("Passwords do not match")
            else:
                resp = api("POST", "/api/auth/register", json={"email": email, "password": password})
                if resp is not None and resp.ok:
                    st.success("Account created. You can log in now.")
                elif resp is not None:
                    st.error(error_text(resp))


# ---------------------------------------------------------------- sidebar

def sidebar() -> dict | None:
    """Render the sidebar; return the selected repository (or None)."""
    with st.sidebar:
        st.write(f"Signed in as **{st.session_state.get('email', '')}**")
        if st.button("Log out"):
            api("POST", "/api/auth/logout")
            st.session_state.clear()
            st.rerun()
        st.divider()
        st.selectbox("LLM provider", ["groq", "openai", "gemini", "best"], key="provider",
                     help="best runs every configured provider and keeps the best-verified answer")
        st.divider()

        resp = api("GET", "/api/repository")
        repos = resp.json() if resp is not None and resp.ok else []
        if not repos:
            st.info("No repositories yet. Ingest one first.")
            return None

        labels = {r["repo_id"]: f"{_short_source(r)} · {r['status']}" for r in repos}
        ids = list(labels)
        current = st.session_state.get("repo_id")
        repo_id = st.selectbox(
            "Repository", ids, index=ids.index(current) if current in ids else 0, format_func=labels.get
        )
        if repo_id != current:
            st.session_state.repo_id = repo_id
            st.session_state.chat = []
        return next(r for r in repos if r["repo_id"] == repo_id)


def _short_source(repo: dict) -> str:
    if repo["source_type"] == "git":
        return repo["source"].rstrip("/").removesuffix(".git").split("/")[-1]
    return f"ZIP {repo['repo_id'][:8]}"


# ---------------------------------------------------------------- pages

def ingest_page(repo: dict | None) -> None:
    st.subheader("Ingest a repository")
    with st.form("ingest", clear_on_submit=True):
        git_url = st.text_input("Public Git URL (https)", placeholder="https://github.com/owner/project")
        st.markdown("**or**")
        upload = st.file_uploader("ZIP archive", type=["zip"])
        if st.form_submit_button("Start ingestion", type="primary"):
            if bool(git_url.strip()) == bool(upload):
                st.error("Provide either a Git URL or a ZIP file (not both).")
            else:
                if upload:
                    resp = api("POST", "/api/repository/ingest",
                               files={"file": (upload.name, upload.getvalue(), "application/zip")})
                else:
                    resp = api("POST", "/api/repository/ingest", data={"git_url": git_url.strip()})
                if resp is not None and resp.ok:
                    st.session_state.repo_id = resp.json()["repo_id"]
                    st.session_state.chat = []
                    st.rerun()
                elif resp is not None:
                    st.error(error_text(resp))

    if repo:
        st.divider()
        status_panel(repo)


def status_panel(repo: dict) -> None:
    st.markdown(f"**Selected:** `{repo['source']}`")
    resp = api("GET", f"/api/repository/{repo['repo_id']}/status")
    if resp is None or not resp.ok:
        return
    s = resp.json()
    st.progress(s["progress"], text=f"{s['status']} · {s.get('stage') or ''} {s.get('message') or ''}")
    if s["status"] == "failed":
        st.error(s.get("error") or "Ingestion failed")
    elif s["status"] == "completed":
        st.success("Ready. Use the Chat, Analyze and Generate tests tabs.")
        if s.get("metadata"):
            st.json(s["metadata"], expanded=False)
    elif st.toggle("Auto-refresh", value=True):
        st.session_state.poll = True  # handled at the end of the script so all tabs render first


def provider() -> str:
    return st.session_state.get("provider", "groq")


def require_ready(repo: dict | None) -> bool:
    if repo is None:
        st.info("Ingest a repository first.")
        return False
    if repo["status"] != "completed":
        st.info(f"Repository is {repo['status']}. Wait for ingestion to finish (see the Ingest tab).")
        return False
    return True


def chat_page(repo: dict | None) -> None:
    if not require_ready(repo):
        return
    history = st.session_state.setdefault("chat", [])
    for msg in history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            show_citations(msg.get("citations", []))

    if question := st.chat_input("Ask about this repository"):
        with st.chat_message("user"):
            st.markdown(question)
        prior = [{"role": m["role"], "content": m["content"]} for m in history[-10:]]
        with st.chat_message("assistant"), st.spinner("Investigating..."):
            resp = api("POST", "/api/chat", json={"repo_id": repo["repo_id"], "question": question, "history": prior,
                                                     "provider": provider()})
            if resp is not None and resp.ok:
                data = resp.json()
                st.markdown(data["answer"])
                extra = data.get("extra", {})
                st.caption(f"{extra.get('provider') or '-'} · {extra.get('model') or ''} · "
                           f"{(extra.get('verification') or {}).get('status', 'unverified')}")
                show_citations(data["citations"])
                for note in extra.get("limitations") or []:
                    st.warning(note)
                history.append({"role": "user", "content": question})
                history.append({"role": "assistant", "content": data["answer"], "citations": data["citations"]})
            elif resp is not None:
                st.error(error_text(resp))


def analyze_page(repo: dict | None) -> None:
    if not require_ready(repo):
        return
    with st.form("analyze"):
        focus = st.selectbox("Focus", ["all", "quality", "security", "structure"])
        path = st.text_input("Limit to path (optional)", placeholder="app/views.py")
        submitted = st.form_submit_button("Analyze", type="primary")
    if submitted:
        with st.spinner("Analyzing..."):
            resp = api("POST", "/api/analyze",
                       json={"repo_id": repo["repo_id"], "focus": focus, "path": path.strip() or None,
                             "provider": provider()})
        render_agent_result(resp)


def tests_page(repo: dict | None) -> None:
    if not require_ready(repo):
        return
    with st.form("tests"):
        target = st.text_input("Target file", placeholder="app/utils.py")
        symbol = st.text_input("Function or class (optional)")
        framework = st.radio("Framework", ["pytest", "unittest"], horizontal=True)
        submitted = st.form_submit_button("Generate tests", type="primary")
    if submitted:
        if not target.strip():
            st.error("Enter a target file.")
            return
        with st.spinner("Generating tests..."):
            resp = api("POST", "/api/generate-tests", json={
                "repo_id": repo["repo_id"], "target_path": target.strip(),
                "symbol": symbol.strip() or None, "framework": framework, "provider": provider(),
            })
        render_agent_result(resp)


def render_agent_result(resp: requests.Response | None) -> None:
    if resp is None:
        return
    if not resp.ok:
        st.error(error_text(resp))
        return
    data = resp.json()
    st.markdown(data["answer"])
    show_citations(data["citations"])
    show_extra(data.get("extra", {}))


# ---------------------------------------------------------------- main

if not st.session_state.get("token"):
    login_screen()
else:
    st.title("🔎 CodeSense")
    selected = sidebar()
    tabs = st.tabs(["Ingest", "Chat", "Analyze", "Generate tests"])
    with tabs[0]:
        ingest_page(selected)
    with tabs[1]:
        chat_page(selected)
    with tabs[2]:
        analyze_page(selected)
    with tabs[3]:
        tests_page(selected)

    if st.session_state.pop("poll", False):
        time.sleep(2)
        st.rerun()
