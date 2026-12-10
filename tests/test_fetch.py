# ZIP safety: path traversal, size limits, corrupt archives.
# Also: GitHub URL validation, shallow clone, commit capture, failures and timeouts.
import io
import os
import shutil
import stat
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pytest

from app.ingest import fetch
from app.ingest.fetch import (
    CloneError,
    CloneTimeoutError,
    FetchError,
    FetchLimits,
    InvalidArchiveError,
    InvalidRepositoryURLError,
    SizeLimitError,
    UnsafeArchiveError,
    clone_repository,
    extract_zip,
    fetch_github,
    fetch_zip,
    validate_github_url,
    validate_ref,
    validate_zip,
)
from app.stores.workspace import WorkspaceManager

LIMITS = FetchLimits(
    max_upload_bytes=5 * 1024 * 1024,
    max_extracted_bytes=10 * 1024 * 1024,
    max_files=50,
    max_compression_ratio=100.0,
    clone_timeout_seconds=60,
)

HAS_GIT = shutil.which("git") is not None
needs_git = pytest.mark.skipif(not HAS_GIT, reason="git not installed")


# --------------------------------------------------------------------------- helpers


def make_zip(path: Path, entries, compression=zipfile.ZIP_DEFLATED) -> Path:
    """entries: list of (name | ZipInfo, bytes)."""
    with zipfile.ZipFile(path, "w", compression=compression) as zf:
        for name, data in entries:
            zf.writestr(name, data)
    return path


def raw_info(name: str, *, mode: int | None = None, flags: int = 0) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo("placeholder")
    info.filename = name  # bypass ZipInfo's own normalisation
    info.orig_filename = name
    info.compress_type = zipfile.ZIP_DEFLATED
    if mode is not None:
        info.external_attr = (mode & 0xFFFF) << 16
        info.create_system = 3  # unix
    info.flag_bits |= flags
    return info


def assert_empty(dest: Path):
    assert not dest.exists() or list(dest.iterdir()) == []


@pytest.fixture
def dest(tmp_path):
    return tmp_path / "out"


# --------------------------------------------------------------------------- GitHub URL validation


@pytest.mark.parametrize(
    "url, expected",
    [
        ("https://github.com/django/django", "https://github.com/django/django.git"),
        ("https://github.com/django/django.git", "https://github.com/django/django.git"),
        ("https://github.com/django/django/", "https://github.com/django/django.git"),
        ("  https://GitHub.com/Owner-1/repo.name_x  ", "https://github.com/Owner-1/repo.name_x.git"),
        ("https://www.github.com/a/b", "https://github.com/a/b.git"),
    ],
)
def test_valid_github_urls(url, expected):
    assert validate_github_url(url) == expected


@pytest.mark.parametrize(
    "url",
    [
        "",
        "http://github.com/a/b",
        "git@github.com:a/b.git",
        "ssh://git@github.com/a/b",
        "file:///etc/passwd",
        "ext::sh -c touch% /tmp/pwned",
        "https://gitlab.com/a/b",
        "https://github.com.evil.com/a/b",
        "https://evil.com/github.com/a/b",
        "https://user:token@github.com/a/b",
        "https://user@github.com/a/b",
        "https://github.com:8443/a/b",
        "https://github.com/a",
        "https://github.com/a/b/tree/main",
        "https://github.com/a/b?x=1",
        "https://github.com/a/b#frag",
        "https://github.com/-a/b",
        "https://github.com/a/..",
        "https://github.com/a/b c",
        "https://github.com/a/b\n--upload-pack=evil",
        "https://github.com/" + "a" * 300 + "/b",
        None,
    ],
)
def test_invalid_github_urls(url):
    with pytest.raises(InvalidRepositoryURLError):
        validate_github_url(url)  # type: ignore[arg-type]


@pytest.mark.parametrize("ref", ["main", "release/1.2", "v1.0.0"])
def test_valid_refs(ref):
    assert validate_ref(ref) == ref


@pytest.mark.parametrize("ref", ["", "-x", "--upload-pack=evil", "a..b", "a b", "x.lock", "a//b", "a/"])
def test_invalid_refs(ref):
    with pytest.raises(InvalidRepositoryURLError):
        validate_ref(ref)


def test_clone_rejects_invalid_url_without_running_git(dest, monkeypatch):
    monkeypatch.setattr(fetch, "_run_command", lambda *a, **k: pytest.fail("git must not run"))
    with pytest.raises(InvalidRepositoryURLError):
        clone_repository("https://evil.com/a/b", dest, limits=LIMITS)
    assert not dest.exists()


# --------------------------------------------------------------------------- git clone (local repos, no network)


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false", *args],
        cwd=cwd, check=True, capture_output=True, text=True,
    ).stdout.strip()


@pytest.fixture
def source_repo(tmp_path):
    repo = tmp_path / "src_repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    (repo / "app.py").write_text("print('hi')\n")
    (repo / "pkg").mkdir()
    (repo / "pkg" / "mod.py").write_text("x = 1\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "first")
    (repo / "README.md").write_text("# readme\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "second")
    return repo


@needs_git
def test_clone_success_records_commit_and_branch(source_repo, dest):
    head = _git(source_repo, "rev-parse", "HEAD")
    result = fetch._clone_into(source_repo.as_uri(), dest, ref=None, limits=LIMITS, source_url="local")
    assert result.source_type == "git"
    assert result.commit == head
    assert result.branch == "main"
    assert result.path == dest
    assert result.file_count == 3  # .git excluded
    assert (dest / "pkg" / "mod.py").read_text() == "x = 1\n"
    # shallow: only one commit present
    assert _git(dest, "rev-list", "--count", "HEAD") == "1"
    assert result.to_dict()["path"] == str(dest)


@needs_git
def test_clone_specific_branch(source_repo, dest):
    _git(source_repo, "checkout", "-q", "-b", "feature")
    (source_repo / "feature.py").write_text("f = 1\n")
    _git(source_repo, "add", "-A")
    _git(source_repo, "commit", "-q", "-m", "feature")
    _git(source_repo, "checkout", "-q", "main")
    result = fetch._clone_into(source_repo.as_uri(), dest, ref="feature", limits=LIMITS, source_url="local")
    assert result.branch == "feature"
    assert (dest / "feature.py").exists()


@needs_git
def test_fetch_github_into_workspace(source_repo, tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "validate_github_url", lambda url: source_repo.as_uri())
    ws = WorkspaceManager(tmp_path / "ws").create("gitrepo")
    (ws.repo_dir / "stale.txt").write_text("stale")
    result = fetch_github(ws, "https://github.com/x/y", limits=LIMITS)
    assert result.path == ws.repo_dir
    assert not (ws.repo_dir / "stale.txt").exists()
    assert (ws.repo_dir / "app.py").exists()
    assert len(result.commit) == 40
    ws.cleanup()  # read-only git objects must not block cleanup
    assert not ws.path.exists()


@needs_git
def test_clone_failure_raises_and_leaves_dest_empty(tmp_path, dest):
    missing = (tmp_path / "does_not_exist").as_uri()
    with pytest.raises(CloneError) as exc:
        fetch._clone_into(missing, dest, ref=None, limits=LIMITS, source_url="x")
    assert "git clone failed" in str(exc.value)
    assert_empty(dest)


@needs_git
def test_clone_unknown_branch_fails(source_repo, dest):
    with pytest.raises(CloneError):
        fetch._clone_into(source_repo.as_uri(), dest, ref="nope", limits=LIMITS, source_url="x")
    assert_empty(dest)


@needs_git
def test_clone_into_non_empty_dest_rejected(source_repo, dest):
    dest.mkdir()
    (dest / "keep.txt").write_text("keep")
    with pytest.raises(CloneError):
        fetch._clone_into(source_repo.as_uri(), dest, ref=None, limits=LIMITS, source_url="x")
    assert (dest / "keep.txt").exists()


@needs_git
def test_clone_timeout_cleans_up(source_repo, dest, monkeypatch):
    real = fetch._run_command

    def slow(cmd, timeout, cwd=None):
        if "clone" in cmd:
            real(cmd, timeout=timeout, cwd=cwd)  # partially populate dest
            raise CloneTimeoutError("Command timed out after 1s")
        return real(cmd, timeout=timeout, cwd=cwd)

    monkeypatch.setattr(fetch, "_run_command", slow)
    with pytest.raises(CloneTimeoutError):
        fetch._clone_into(source_repo.as_uri(), dest, ref=None, limits=LIMITS, source_url="x")
    assert_empty(dest)


def test_run_command_timeout_kills_process():
    start = time.monotonic()
    with pytest.raises(CloneTimeoutError):
        fetch._run_command([sys.executable, "-c", "import time; time.sleep(60)"], timeout=1)
    assert time.monotonic() - start < 20


def test_run_command_missing_executable():
    with pytest.raises(CloneError):
        fetch._run_command(["definitely-not-a-real-binary-xyz"], timeout=5)


@needs_git
def test_clone_enforces_file_limit(source_repo, dest):
    tight = FetchLimits(max_files=2, clone_timeout_seconds=60)
    with pytest.raises(SizeLimitError):
        fetch._clone_into(source_repo.as_uri(), dest, ref=None, limits=tight, source_url="x")
    assert_empty(dest)


@needs_git
def test_clone_enforces_size_limit(source_repo, dest):
    (source_repo / "big.bin").write_bytes(os.urandom(4096))
    _git(source_repo, "add", "-A")
    _git(source_repo, "commit", "-q", "-m", "big")
    tight = FetchLimits(max_extracted_bytes=1024, clone_timeout_seconds=60)
    with pytest.raises(SizeLimitError):
        fetch._clone_into(source_repo.as_uri(), dest, ref=None, limits=tight, source_url="x")
    assert_empty(dest)


@needs_git
def test_clone_checks_out_symlinks_as_plain_files(source_repo, dest):
    blob = subprocess.run(
        ["git", "hash-object", "-w", "--stdin"], cwd=source_repo, input="../../../../etc/passwd",
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    _git(source_repo, "update-index", "--add", "--cacheinfo", f"120000,{blob},evil_link")
    _git(source_repo, "commit", "-q", "-m", "symlink")
    fetch._clone_into(source_repo.as_uri(), dest, ref=None, limits=LIMITS, source_url="x")
    link = dest / "evil_link"
    assert link.exists() and not link.is_symlink()
    assert link.read_text() == "../../../../etc/passwd"


@pytest.mark.skipif(os.environ.get("CODESENSE_NETWORK_TESTS") != "1", reason="set CODESENSE_NETWORK_TESTS=1")
@needs_git
def test_real_github_clone(dest):
    result = clone_repository("https://github.com/octocat/Hello-World", dest, limits=LIMITS)
    assert result.commit and len(result.commit) == 40
    assert result.file_count >= 1


# --------------------------------------------------------------------------- ZIP: success


def test_zip_extract_success(tmp_path, dest):
    z = make_zip(tmp_path / "ok.zip", [("a.py", b"x=1\n"), ("pkg/b.py", b"y=2\n"), ("docs/", b"")])
    result = extract_zip(z, dest, LIMITS)
    assert result.source_type == "zip"
    assert result.path == dest
    assert result.file_count == 2
    assert result.total_bytes == 8
    assert (dest / "pkg" / "b.py").read_bytes() == b"y=2\n"
    assert (dest / "docs").is_dir()
    assert len(result.archive_sha256) == 64
    assert result.commit is None


def test_zip_single_top_level_dir_becomes_root(tmp_path, dest):
    z = make_zip(tmp_path / "gh.zip", [("project-main/", b""), ("project-main/app.py", b"x"), ("project-main/a/b.py", b"y")])
    result = extract_zip(z, dest, LIMITS)
    assert result.path == dest / "project-main"
    assert (result.path / "a" / "b.py").exists()


def test_zip_stored_and_backslash_names(tmp_path, dest):
    z = make_zip(tmp_path / "s.zip", [(raw_info("dir\\file.txt"), b"hello")], compression=zipfile.ZIP_STORED)
    result = extract_zip(z, dest, LIMITS)
    assert (dest / "dir" / "file.txt").read_bytes() == b"hello"
    assert result.file_count == 1


def test_fetch_zip_into_workspace(tmp_path):
    ws = WorkspaceManager(tmp_path / "ws").create("ziprepo")
    (ws.repo_dir / "stale.txt").write_text("stale")
    z = make_zip(tmp_path / "ok.zip", [("main.py", b"print(1)")])
    result = fetch_zip(ws, z, limits=LIMITS)
    assert result.path == ws.repo_dir
    assert (ws.repo_dir / "main.py").exists()
    assert not (ws.repo_dir / "stale.txt").exists()


def test_fetch_zip_bad_archive_leaves_workspace_untouched(tmp_path):
    ws = WorkspaceManager(tmp_path / "ws").create("keep")
    (ws.repo_dir / "existing.py").write_text("keep")
    z = make_zip(tmp_path / "evil.zip", [(raw_info("../evil.py"), b"x")])
    with pytest.raises(UnsafeArchiveError):
        fetch_zip(ws, z, limits=LIMITS)
    assert (ws.repo_dir / "existing.py").read_text() == "keep"


# --------------------------------------------------------------------------- ZIP: path traversal / absolute paths


@pytest.mark.parametrize(
    "name",
    [
        "../evil.py",
        "a/../../evil.py",
        "..\\evil.py",
        "a\\..\\..\\evil.py",
        "/etc/passwd",
        "\\Windows\\evil.dll",
        "C:/Windows/evil.dll",
        "C:\\evil.txt",
        "c:evil.txt",
        "a/file:stream",
        "con.txt",
        "a/NUL",
        "trailing.",
        "a/\x01ctrl",
    ],
)
def test_zip_unsafe_names_rejected(tmp_path, dest, name):
    z = make_zip(tmp_path / "evil.zip", [("ok.py", b"ok"), (raw_info(name), b"pwned")])
    with pytest.raises(UnsafeArchiveError):
        extract_zip(z, dest, LIMITS)
    assert_empty(dest)
    assert not (tmp_path / "evil.py").exists()


def test_zip_traversal_never_writes_outside(tmp_path):
    dest = tmp_path / "deep" / "out"
    z = make_zip(tmp_path / "evil.zip", [(raw_info("../../escaped.txt"), b"pwned")])
    with pytest.raises(UnsafeArchiveError):
        extract_zip(z, dest, LIMITS)
    assert not (tmp_path / "escaped.txt").exists()


# --------------------------------------------------------------------------- ZIP: symlinks, encryption, duplicates


def test_zip_symlink_entry_rejected(tmp_path, dest):
    info = raw_info("link", mode=stat.S_IFLNK | 0o777)
    z = make_zip(tmp_path / "ln.zip", [("ok.py", b"ok"), (info, b"/etc/passwd")])
    with pytest.raises(UnsafeArchiveError, match="Symbolic link"):
        extract_zip(z, dest, LIMITS)
    assert_empty(dest)


def test_zip_symlink_then_write_through_rejected(tmp_path, dest):
    # Classic attack: a symlink entry followed by a file "through" that link.
    info = raw_info("dir", mode=stat.S_IFLNK | 0o777)
    z = make_zip(tmp_path / "ln2.zip", [(info, str(tmp_path).encode()), (raw_info("dir/pwned.txt"), b"x")])
    with pytest.raises(UnsafeArchiveError):
        extract_zip(z, dest, LIMITS)
    assert not (tmp_path / "pwned.txt").exists()


def test_zip_encrypted_entry_rejected(tmp_path, dest):
    z = make_zip(tmp_path / "enc.zip", [("secret.txt", b"data")], compression=zipfile.ZIP_STORED)
    # zipfile clears flag bits on write, so set the "encrypted" bit in the raw headers.
    data = bytearray(z.read_bytes())
    for sig, off in ((b"PK\x03\x04", 6), (b"PK\x01\x02", 8)):
        idx = data.find(sig)
        data[idx + off] |= 0x1
    z.write_bytes(bytes(data))
    with pytest.raises(UnsafeArchiveError, match="Encrypted"):
        extract_zip(z, dest, LIMITS)


def test_zip_duplicate_entries_rejected(tmp_path, dest):
    buf = tmp_path / "dup.zip"
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("a.py", b"one")
        with pytest.warns(UserWarning):
            zf.writestr("a.py", b"two")
    with pytest.raises(UnsafeArchiveError, match="Duplicate"):
        extract_zip(buf, dest, LIMITS)


def test_zip_case_insensitive_duplicate_rejected(tmp_path, dest):
    z = make_zip(tmp_path / "case.zip", [("README.md", b"a"), ("readme.md", b"b")])
    with pytest.raises(UnsafeArchiveError):
        extract_zip(z, dest, LIMITS)


def test_zip_file_dir_conflict_rejected(tmp_path, dest):
    z = make_zip(tmp_path / "conf.zip", [("a", b"file"), ("a/b.py", b"x")])
    with pytest.raises(UnsafeArchiveError):
        extract_zip(z, dest, LIMITS)


# --------------------------------------------------------------------------- ZIP: limits / bombs


def test_zip_bomb_compression_ratio_rejected(tmp_path, dest):
    z = make_zip(tmp_path / "bomb.zip", [("zeros.bin", b"\0" * (5 * 1024 * 1024))])
    assert z.stat().st_size < 50_000
    with pytest.raises(SizeLimitError, match="compression ratio"):
        extract_zip(z, dest, LIMITS)
    assert_empty(dest)


def test_zip_total_extracted_size_limit(tmp_path, dest):
    z = make_zip(tmp_path / "big.zip", [(f"f{i}.bin", os.urandom(1000)) for i in range(5)])
    with pytest.raises(SizeLimitError, match="expands beyond"):
        extract_zip(z, dest, FetchLimits(max_extracted_bytes=3000))
    assert_empty(dest)


def test_zip_file_count_limit(tmp_path, dest):
    z = make_zip(tmp_path / "many.zip", [(f"f{i}.txt", b"x") for i in range(11)])
    with pytest.raises(SizeLimitError):
        extract_zip(z, dest, FetchLimits(max_files=10))
    # exactly at the limit is fine
    z2 = make_zip(tmp_path / "ten.zip", [(f"f{i}.txt", b"x") for i in range(10)])
    assert extract_zip(z2, tmp_path / "ok", FetchLimits(max_files=10)).file_count == 10


def test_zip_compressed_size_limit(tmp_path, dest):
    z = make_zip(tmp_path / "upload.zip", [("r.bin", os.urandom(4096))])
    with pytest.raises(SizeLimitError, match="limit is"):
        extract_zip(z, dest, FetchLimits(max_upload_bytes=1024))
    assert not dest.exists()


def test_zip_lying_header_detected_and_cleaned(tmp_path, dest):
    """Declared size smaller than actual data: must fail, leaving nothing behind."""
    real = os.urandom(200_000)
    z = make_zip(tmp_path / "liar.zip", [("small.txt", b"ok"), ("liar.bin", real)], compression=zipfile.ZIP_STORED)
    data = bytearray(z.read_bytes())
    # Patch uncompressed-size field of liar.bin in local and central headers to 10.
    for sig, off in ((b"PK\x03\x04", 22), (b"PK\x01\x02", 24)):
        idx = data.find(sig)
        idx = data.find(sig, idx + 1)  # second entry = liar.bin
        data[idx + off: idx + off + 4] = (10).to_bytes(4, "little")
    z.write_bytes(bytes(data))
    with pytest.raises(FetchError):
        extract_zip(z, dest, LIMITS)
    assert_empty(dest)


def test_streaming_check_catches_oversized_entry(tmp_path, dest, monkeypatch):
    """Even if validation were bypassed, the streaming byte counter stops extraction."""
    z = make_zip(tmp_path / "s.zip", [("a.bin", os.urandom(300_000))])
    planned = validate_zip(z, LIMITS)
    dest.mkdir()
    with pytest.raises(SizeLimitError):
        fetch._extract_planned(z, planned, dest.resolve(), FetchLimits(max_extracted_bytes=100_000))


# --------------------------------------------------------------------------- ZIP: corrupt / invalid input


def test_not_a_zip(tmp_path, dest):
    p = tmp_path / "x.zip"
    p.write_text("this is not a zip")
    with pytest.raises(InvalidArchiveError):
        extract_zip(p, dest, LIMITS)


def test_empty_file(tmp_path, dest):
    p = tmp_path / "e.zip"
    p.write_bytes(b"")
    with pytest.raises(InvalidArchiveError):
        extract_zip(p, dest, LIMITS)


def test_missing_file(tmp_path, dest):
    with pytest.raises(InvalidArchiveError):
        extract_zip(tmp_path / "nope.zip", dest, LIMITS)


def test_zip_with_no_files(tmp_path, dest):
    z = make_zip(tmp_path / "dirs.zip", [("only/", b"")])
    with pytest.raises(InvalidArchiveError):
        extract_zip(z, dest, LIMITS)


def test_truncated_zip(tmp_path, dest):
    z = make_zip(tmp_path / "t.zip", [("a.bin", os.urandom(50_000))])
    data = z.read_bytes()
    z.write_bytes(data[: len(data) // 2])
    with pytest.raises(InvalidArchiveError):
        extract_zip(z, dest, LIMITS)


def test_corrupt_member_data(tmp_path, dest):
    z = make_zip(tmp_path / "c.zip", [("a.txt", b"A" * 10_000)])
    data = bytearray(z.read_bytes())
    start = 30 + len("a.txt")  # local header + name -> compressed data
    for i in range(start, start + 20):
        data[i] ^= 0xFF
    z.write_bytes(bytes(data))
    with pytest.raises(InvalidArchiveError):
        extract_zip(z, dest, LIMITS)
    assert_empty(dest)


def test_extract_into_non_empty_dest_rejected(tmp_path, dest):
    dest.mkdir()
    (dest / "keep").write_text("k")
    z = make_zip(tmp_path / "ok.zip", [("a.py", b"x")])
    with pytest.raises(FetchError):
        extract_zip(z, dest, LIMITS)
    assert (dest / "keep").exists()


# --------------------------------------------------------------------------- config integration


def test_limits_from_settings(monkeypatch):
    from app import config

    monkeypatch.setenv("MAX_UPLOAD_MB", "7")
    monkeypatch.setenv("MAX_EXTRACTED_MB", "9")
    monkeypatch.setenv("MAX_REPO_FILES", "123")
    monkeypatch.setenv("MAX_COMPRESSION_RATIO", "42.5")
    monkeypatch.setenv("CLONE_TIMEOUT_SECONDS", "33")
    limits = FetchLimits.from_settings(config.load_settings())
    assert limits.max_upload_bytes == 7 * 1024 * 1024
    assert limits.max_extracted_bytes == 9 * 1024 * 1024
    assert limits.max_files == 123
    assert limits.max_compression_ratio == 42.5
    assert limits.clone_timeout_seconds == 33


@pytest.mark.parametrize("value", ["abc", "0", "-5"])
def test_invalid_limit_config_rejected(monkeypatch, value):
    from app import config

    monkeypatch.setenv("MAX_REPO_FILES", value)
    with pytest.raises(ValueError):
        config.load_settings()
