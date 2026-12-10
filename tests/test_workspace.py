# Workspace isolation: repo_id validation, safe joins, cleanup never escapes the root.
import os
import sys
from pathlib import Path

import pytest

from app.stores.workspace import (
    Workspace,
    WorkspaceError,
    WorkspaceManager,
    remove_tree,
    safe_join,
    validate_repo_id,
)


@pytest.fixture
def manager(tmp_path):
    return WorkspaceManager(tmp_path / "workspaces")


def _make_dir_link(link: Path, target: Path) -> None:
    """Create a directory symlink, or a junction on Windows without symlink rights."""
    try:
        os.symlink(target, link, target_is_directory=True)
        return
    except (OSError, NotImplementedError):
        pass
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
        return
    pytest.skip("Cannot create directory links on this platform")


def test_create_builds_layout(manager):
    ws = manager.create("repo1")
    assert ws.path == manager.root / "repo1"
    assert ws.repo_dir.is_dir() and ws.images_dir.is_dir()
    assert manager.list_ids() == ["repo1"]


def test_create_generates_unique_ids(manager):
    a, b = manager.create(), manager.create()
    assert a.repo_id != b.repo_id
    assert a.path != b.path
    validate_repo_id(a.repo_id)


def test_create_duplicate_rejected(manager):
    manager.create("dup")
    with pytest.raises(WorkspaceError):
        manager.create("dup")


@pytest.mark.parametrize(
    "bad",
    ["", "../evil", "a/b", "a\\b", ".hidden", "-flag", "x" * 65, "con", "NUL", "a b", "C:", 123],
)
def test_invalid_repo_ids_rejected(manager, bad):
    with pytest.raises(WorkspaceError):
        manager.create(bad)  # type: ignore[arg-type]
    with pytest.raises(WorkspaceError):
        manager.get(bad)  # type: ignore[arg-type]
    assert not any(manager.root.iterdir())


def test_validate_repo_id_rejects_none():
    with pytest.raises(WorkspaceError):
        validate_repo_id(None)  # type: ignore[arg-type]


def test_workspaces_are_isolated(manager):
    a, b = manager.create("alpha"), manager.create("beta")
    (a.repo_dir / "f.txt").write_text("a")
    (b.repo_dir / "f.txt").write_text("b")
    assert manager.delete("alpha") is True
    assert not a.path.exists()
    assert (b.repo_dir / "f.txt").read_text() == "b"
    assert manager.list_ids() == ["beta"]


def test_delete_missing_returns_false(manager):
    assert manager.delete("nothere") is False


def test_get_missing_raises(manager):
    with pytest.raises(WorkspaceError):
        manager.get("missing")
    ws = manager.get_or_create("missing")
    assert manager.get("missing").path == ws.path


@pytest.mark.parametrize("rel", ["../x", "a/../../x", "/etc/passwd", "C:/Windows", "\\\\server\\share"])
def test_safe_join_rejects_escapes(tmp_path, rel):
    with pytest.raises(WorkspaceError):
        safe_join(tmp_path, rel)


def test_safe_join_allows_nested(tmp_path):
    assert safe_join(tmp_path, "a/b/c.py") == tmp_path / "a" / "b" / "c.py"


def test_workspace_resolve_stays_in_repo(manager):
    ws = manager.create("r")
    assert ws.resolve("src/app.py") == ws.repo_dir / "src" / "app.py"
    with pytest.raises(WorkspaceError):
        ws.resolve("../images/x.png")


def test_remove_tree_refuses_outside_root(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("keep")
    with pytest.raises(WorkspaceError):
        remove_tree(outside, root)
    with pytest.raises(WorkspaceError):
        remove_tree(root, root)
    assert (outside / "keep.txt").exists()


def test_cleanup_does_not_follow_links(manager, tmp_path):
    outside = tmp_path / "precious"
    outside.mkdir()
    (outside / "keep.txt").write_text("keep")
    ws = manager.create("linky")
    _make_dir_link(ws.repo_dir / "escape", outside)
    manager.delete("linky")
    assert not ws.path.exists()
    assert (outside / "keep.txt").read_text() == "keep"


def test_workspace_itself_as_link_is_unlinked_not_followed(manager, tmp_path):
    outside = tmp_path / "precious2"
    outside.mkdir()
    (outside / "keep.txt").write_text("keep")
    manager.root.mkdir(parents=True, exist_ok=True)
    _make_dir_link(manager.root / "evil", outside)
    manager.delete("evil")
    assert (outside / "keep.txt").exists()
    assert not (manager.root / "evil").exists()


def test_cleanup_removes_readonly_files(manager):
    ws = manager.create("ro")
    f = ws.repo_dir / ".git" / "objects" / "pack.idx"
    f.parent.mkdir(parents=True)
    f.write_text("x")
    os.chmod(f, 0o444)
    ws.cleanup()
    assert not ws.path.exists()


def test_reset_repo_dir_empties_previous_content(manager):
    ws = manager.create("reset")
    (ws.repo_dir / "old.txt").write_text("old")
    (ws.images_dir / "shot.png").write_bytes(b"png")
    ws.reset_repo_dir()
    assert list(ws.repo_dir.iterdir()) == []
    assert (ws.images_dir / "shot.png").exists()


def test_default_root_comes_from_settings(tmp_path, monkeypatch):
    from app import config

    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    config.get_settings.cache_clear()
    try:
        assert WorkspaceManager().root == (tmp_path / "data" / "workspaces").resolve()
    finally:
        config.get_settings.cache_clear()


def test_workspace_repr_and_direct_construction(tmp_path):
    ws = Workspace(tmp_path, "abc")
    assert "abc" in repr(ws)
    assert not ws.exists()
