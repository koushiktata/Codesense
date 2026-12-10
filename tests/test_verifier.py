# Verifier: rejects citations to missing files or invalid line ranges.
"""Citation verifier against a real (temporary) workspace."""

import pytest

from app.agent.nodes import parse_citations, verify_citations
from app.stores import WorkspaceManager


@pytest.fixture
def ws(tmp_path):
    w = WorkspaceManager(tmp_path / "ws").create("repo1")
    (w.repo_dir / "app").mkdir()
    (w.repo_dir / "app" / "views.py").write_text("a\nb\nc\nd\ne\n")
    (w.images_dir / "shot.png").write_bytes(b"\x89PNG\r\n")
    return w


def test_parse_citations() -> None:
    text = "See [app/views.py:2-4] and [app/views.py:5], again [app/views.py:2-4]; [note:1] ignored."
    assert parse_citations(text) == [("app/views.py", 2, 4), ("app/views.py", 5, 5)]


def test_valid_citations_pass(ws) -> None:
    valid, result = verify_citations("x [app/views.py:1-5] y [app/views.py:3]", ws)
    assert result.passed and [c.end_line for c in valid] == [5, 3]


@pytest.mark.parametrize("cite,reason", [
    ("[app/missing.py:1-2]", "file not found"),
    ("[app/views.py:4-2]", "invalid line range"),
    ("[app/views.py:0-2]", "invalid line range"),
    ("[app/views.py:3-9]", "exceeds file length (5 lines)"),
    ("[../secret.py:1-1]", "file not found"),
    ("[/etc/passwd:1-1]", "file not found"),
])
def test_invalid_citations_rejected(ws, cite, reason) -> None:
    valid, result = verify_citations(f"claim {cite}", ws)
    assert not result.passed and valid == []
    assert reason in result.errors[0]


def test_mixed_keeps_only_valid(ws) -> None:
    valid, result = verify_citations("[app/views.py:1-2] [app/views.py:1-99]", ws)
    assert not result.passed and len(valid) == 1


def test_screenshot_citation(ws) -> None:
    assert verify_citations("[images/shot.png:1-1]", ws)[1].passed
    assert not verify_citations("[images/shot.png:2-3]", ws)[1].passed


def test_no_citations_requires_honest_gap(ws) -> None:
    assert not verify_citations("It is in the views module.", ws)[1].passed
    assert verify_citations("Insufficient evidence: no login code found.", ws)[1].passed
