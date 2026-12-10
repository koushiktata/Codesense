"""ToolNode tools against a real offline index (teammates' pipeline + stores)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from app.agent.contracts import RequestMode, ToolName
from app.agent.nodes import MODE_TOOLS
from app.agent.tools import build_tools
from app.stores import WorkspaceError

VIEWS = "src/oscar/apps/basket/views.py"


def _tools(index, mode=RequestMode.ANALYZE):
    return {t.name: t for t in build_tools(index, MODE_TOOLS[mode])}


def _call(tool, **args):
    msg = tool.invoke({"name": tool.name, "args": args, "id": "x", "type": "tool_call"})
    return msg.content, msg.artifact


def test_only_allowed_tools_are_built(real_index) -> None:
    assert set(_tools(real_index, RequestMode.CHAT)) == {t.value for t in MODE_TOOLS[RequestMode.CHAT]}
    assert "static_scan" not in _tools(real_index, RequestMode.GENERATE_TESTS)


def test_semantic_and_keyword_search(real_index) -> None:
    tools = _tools(real_index)
    text, art = _call(tools["semantic_search"], query="basket voucher form", k=5)
    assert art["chunks"] and "<untrusted_repository_content" in text
    assert all(f"[{c.path}:{c.start_line}-{c.end_line}]" in text for c in art["chunks"])
    text, art = _call(tools["keyword_search"], query="BasketView", k=3, modality="code")
    assert art["chunks"] and all(c.modality.value == "code" for c in art["chunks"])


def test_graph_traverse(real_index) -> None:
    text, art = _call(_tools(real_index)["graph_traverse"], name="BasketView", direction="out")
    assert "symbol:oscar.apps.basket.views.BasketView" in text
    assert art["graph"].root_ids == ("symbol:oscar.apps.basket.views.BasketView",)


def test_read_file_and_isolation(real_index) -> None:
    tool = _tools(real_index)["read_file"]
    text, art = _call(tool, path=VIEWS, start_line=1, end_line=3)
    assert f"[{VIEWS}:1-3] (file has 32 lines)" in text
    assert art["chunks"][0].start_line == 1
    for bad in ("../../etc/passwd", "/etc/passwd", "..\\\\x.py"):
        with pytest.raises(WorkspaceError):
            tool.func(path=bad)


def test_find_images(real_index) -> None:
    text, art = _call(_tools(real_index)["find_images"], query="basket voucher code screenshot")
    assert art["images"] == ["docs/screenshots/basket_voucher_code.png"]
    assert "[docs/screenshots/basket_voucher_code.png:1-1]" in text


def _tree_hash(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        h.update(p.relative_to(root).as_posix().encode())
        if p.is_file():
            h.update(p.read_bytes())
    return h.hexdigest()


def test_static_scan_is_read_only(real_index) -> None:
    root = real_index.workspace.path
    before = _tree_hash(root)
    text, art = _call(_tools(real_index)["static_scan"], path="src")
    assert _tree_hash(root) == before          # nothing written, no .ruff_cache
    assert not list(root.rglob(".ruff_cache"))
    assert {f.tool for f in art["findings"]} <= {"ruff", "bandit"}
    assert all(not f.path.startswith("/") for f in art["findings"])


def test_static_scan_rejects_escape(real_index) -> None:
    with pytest.raises(WorkspaceError):
        _tools(real_index)["static_scan"].func(path="../../")


def test_every_tool_name_is_known(real_index) -> None:
    assert set(_tools(real_index)) == {t.value for t in ToolName}


def test_symlink_escape_is_rejected(real_index, tmp_path) -> None:
    outside = tmp_path / "secret.txt"
    outside.write_text("TOP SECRET\n", encoding="utf-8")
    link = real_index.workspace.source_root() / "src" / "leak.txt"
    link.symlink_to(outside)
    with pytest.raises(WorkspaceError):
        _tools(real_index)["read_file"].func(path="src/leak.txt")
    assert real_index.workspace.is_file("src/leak.txt") is False


def test_search_output_is_bounded(real_index) -> None:
    _, art = _call(_tools(real_index)["semantic_search"], query="basket", k=500)
    assert len(art["chunks"]) <= 12
    text, _ = _call(_tools(real_index)["read_file"], path=VIEWS, start_line=1, end_line=100000)
    assert "(file has 32 lines)" in text


def test_static_scan_findings_are_structured_and_never_execute_code(tmp_path) -> None:
    from app.agent.tools import run_static_scan

    marker = tmp_path / "executed.txt"
    src = tmp_path / "repo"
    src.mkdir()
    (src / "bad.py").write_text(
        "import os\nimport yaml\n"
        f"open({str(marker)!r}, 'w').write('ran')\n"
        "def f(data):\n    return eval(data)\n"
        "def g(s):\n    return yaml.load(s)\n"
        "def h(cmd):\n    os.system(cmd)\n", encoding="utf-8")
    before = sorted(p.name for p in src.iterdir())
    findings, errors = run_static_scan(src, src)
    assert errors == [] and not marker.exists()            # repository code never ran
    assert sorted(p.name for p in src.iterdir()) == before  # nothing written
    bandit = {f.rule_id: f for f in findings if f.tool == "bandit"}
    assert {"B307", "B506", "B605"} <= set(bandit)
    assert bandit["B307"].severity == "medium" and "literal_eval" in bandit["B307"].remediation
    assert all(f.path == "bad.py" and f.start_line >= 1 and f.remediation for f in findings)


def test_static_scan_reports_missing_scanner(tmp_path, monkeypatch) -> None:
    import sys

    from app.agent import tools as tools_mod

    monkeypatch.setattr(tools_mod, "_scanner", lambda m: [sys.executable, "-m", f"no_such_{m}"])
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    findings, errors = tools_mod.run_static_scan(tmp_path, tmp_path)
    assert findings == [] and len(errors) == 2 and all("unavailable" in e for e in errors)


def test_tools_are_bound_to_one_repository(real_index) -> None:
    """Tool schemas expose no repo_id: the model cannot reach another repository."""
    for tool in _tools(real_index).values():
        assert "repo_id" not in tool.args
