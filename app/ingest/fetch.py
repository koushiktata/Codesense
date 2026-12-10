# Fetch: git clone --depth 1 (records branch/commit) or safe ZIP extract
# (size limits, path-traversal checks, corrupt-archive handling).
"""Fetch a repository into a workspace.

Two sources are supported:

* GitHub HTTPS URLs, shallow-cloned with ``git clone --depth 1``. The commit
  hash and branch are recorded. Clones run without prompts, credential
  helpers, LFS smudging or submodules, and with symlinks checked out as plain
  files. A wall-clock timeout kills the whole git process tree.
* ZIP archives, validated entry by entry before anything is written:
  no absolute paths, drive letters, ``..`` components, symlinks, encrypted or
  duplicate entries; compressed size, entry count, total uncompressed size and
  per-entry compression ratio are bounded, and the byte counts are re-checked
  while streaming so a lying header cannot bypass the limits.

Both paths produce a :class:`FetchResult` whose ``path`` is the source tree
root the walker should scan.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
import subprocess
import sys
import tempfile
import zipfile
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

from app.config import Settings, get_settings
from app.stores.workspace import Workspace, empty_dir, is_within

# --------------------------------------------------------------------------- errors


class FetchError(Exception):
    """Base class for all fetch failures (safe to show to the user)."""


class InvalidRepositoryURLError(FetchError):
    pass


class CloneError(FetchError):
    pass


class CloneTimeoutError(CloneError):
    pass


class InvalidArchiveError(FetchError):
    """Not a ZIP, corrupt, or unreadable."""


class UnsafeArchiveError(FetchError):
    """Traversal, absolute path, symlink, encrypted or duplicate entry."""


class SizeLimitError(FetchError):
    """File count, compressed size, extracted size or compression ratio exceeded."""


# --------------------------------------------------------------------------- limits / result


@dataclass(frozen=True)
class FetchLimits:
    max_upload_bytes: int = 100 * 1024 * 1024
    max_extracted_bytes: int = 500 * 1024 * 1024
    max_files: int = 20000
    max_compression_ratio: float = 100.0
    clone_timeout_seconds: int = 120
    # Ratio check only applies to entries at least this large; tiny highly
    # compressible files (e.g. blank lines) are harmless.
    ratio_min_bytes: int = 1024 * 1024

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> "FetchLimits":
        s = settings or get_settings()
        return cls(
            max_upload_bytes=s.max_upload_bytes,
            max_extracted_bytes=s.max_extracted_bytes,
            max_files=s.max_repo_files,
            max_compression_ratio=s.max_compression_ratio,
            clone_timeout_seconds=s.clone_timeout_seconds,
        )


@dataclass
class FetchResult:
    source_type: str                 # "git" or "zip"
    path: Path                       # root of the source tree to walk
    file_count: int
    total_bytes: int
    source_url: str | None = None
    branch: str | None = None
    commit: str | None = None
    archive_sha256: str | None = None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["path"] = str(self.path)
        return data


# --------------------------------------------------------------------------- GitHub URL validation

_GITHUB_HOSTS = {"github.com", "www.github.com"}
_OWNER_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$")
_REPO_RE = re.compile(r"^[A-Za-z0-9._-]{1,100}$")
_REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,199}$")


def validate_github_url(url: str) -> str:
    """Validate a public GitHub repository URL and return its canonical clone URL.

    Accepts ``https://github.com/<owner>/<repo>`` with optional ``.git`` suffix
    or trailing slash. Rejects other schemes and hosts, embedded credentials,
    ports, query strings, fragments, and extra path segments.
    """
    if not isinstance(url, str):
        raise InvalidRepositoryURLError("Repository URL must be a string")
    url = url.strip()
    if not url or len(url) > 300:
        raise InvalidRepositoryURLError("Repository URL is empty or too long")
    if any(ch.isspace() or ord(ch) < 0x20 for ch in url):
        raise InvalidRepositoryURLError("Repository URL contains whitespace or control characters")
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError as exc:
        raise InvalidRepositoryURLError(f"Malformed repository URL: {exc}") from exc
    if parts.scheme.lower() != "https":
        raise InvalidRepositoryURLError("Only https:// GitHub URLs are supported")
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        raise InvalidRepositoryURLError("Credentials in the repository URL are not allowed")
    if port is not None:
        raise InvalidRepositoryURLError("Ports in the repository URL are not allowed")
    host = (parts.hostname or "").lower()
    if host not in _GITHUB_HOSTS:
        raise InvalidRepositoryURLError("Only github.com repositories are supported")
    if parts.query or parts.fragment:
        raise InvalidRepositoryURLError("Query strings and fragments are not allowed")

    segments = [s for s in parts.path.split("/") if s]
    if len(segments) != 2:
        raise InvalidRepositoryURLError("URL must have the form https://github.com/<owner>/<repo>")
    owner, repo = segments
    if repo.endswith(".git"):
        repo = repo[:-4]
    if not _OWNER_RE.fullmatch(owner):
        raise InvalidRepositoryURLError(f"Invalid GitHub owner: {owner!r}")
    if not _REPO_RE.fullmatch(repo) or repo in {".", ".."}:
        raise InvalidRepositoryURLError(f"Invalid GitHub repository name: {repo!r}")
    return f"https://github.com/{owner}/{repo}.git"


def validate_ref(ref: str) -> str:
    if not isinstance(ref, str) or not _REF_RE.fullmatch(ref) or ".." in ref or ref.endswith((".lock", "/")) or "//" in ref:
        raise InvalidRepositoryURLError(f"Invalid branch or tag name: {ref!r}")
    return ref


# --------------------------------------------------------------------------- process helpers


def _git_env() -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        GIT_TERMINAL_PROMPT="0",      # never prompt for credentials
        GCM_INTERACTIVE="never",      # Git Credential Manager: no GUI
        GIT_ASKPASS="",
        SSH_ASKPASS="",
        GIT_LFS_SKIP_SMUDGE="1",      # don't download LFS blobs
    )
    return env


def _kill_tree(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15,
            )
        else:
            os.killpg(proc.pid, 9)
    except Exception:
        pass
    try:
        proc.kill()
    except Exception:
        pass
    try:
        proc.wait(timeout=10)
    except Exception:
        pass


def _run_command(cmd: list[str], timeout: float, cwd: Path | None = None) -> tuple[int, str, str]:
    """Run ``cmd`` with a hard timeout that kills the whole process tree.

    Output goes to temp files rather than pipes, so orphaned grandchildren
    (e.g. git-remote-https) cannot keep the call blocked after a timeout.
    Returns ``(returncode, stdout, stderr)``.
    """
    popen_kwargs: dict = {}
    if sys.platform == "win32":
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    else:
        popen_kwargs["start_new_session"] = True
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        try:
            proc = subprocess.Popen(
                cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                cwd=str(cwd) if cwd else None, env=_git_env(), **popen_kwargs,
            )
        except FileNotFoundError as exc:
            raise CloneError(f"Executable not found: {cmd[0]}") from exc
        try:
            returncode = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            _kill_tree(proc)
            raise CloneTimeoutError(f"Command timed out after {timeout:g}s") from exc
        out.seek(0)
        err.seek(0)
        return (
            returncode,
            out.read().decode("utf-8", "replace"),
            err.read().decode("utf-8", "replace"),
        )


_SAFE_CLONE_CONFIG = [
    "-c", "core.symlinks=false",        # check symlinks out as plain text files
    "-c", "core.protectNTFS=true",
    "-c", "core.protectHFS=true",
    "-c", "credential.helper=",         # no credential helpers / popups
    "-c", "submodule.recurse=false",
    "-c", "protocol.ext.allow=never",
    "-c", "advice.detachedHead=false",
    "-c", "filter.lfs.smudge=",
    "-c", "filter.lfs.process=",
    "-c", "filter.lfs.required=false",
]


def _git_clone(remote: str, dest: Path, *, timeout: float, ref: str | None = None) -> None:
    """Shallow-clone ``remote`` into the (empty) ``dest`` directory. No URL validation here."""
    cmd = ["git", *_SAFE_CLONE_CONFIG, "clone", "--depth", "1", "--single-branch", "--no-tags", "--quiet"]
    if ref:
        cmd += ["--branch", validate_ref(ref)]
    cmd += ["--", remote, str(dest)]
    code, _out, err = _run_command(cmd, timeout=timeout)
    if code != 0:
        message = err.strip().splitlines()[-1] if err.strip() else f"git exited with code {code}"
        raise CloneError(f"git clone failed: {message[:500]}")


def _git_output(repo: Path, *args: str, timeout: float = 30) -> str | None:
    code, out, _err = _run_command(["git", "-C", str(repo), *args], timeout=timeout)
    return out.strip() if code == 0 and out.strip() else None


# --------------------------------------------------------------------------- tree scanning


def _is_link_or_reparse(path: Path) -> bool:
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode):
        return True
    attrs = getattr(st, "st_file_attributes", 0)
    return bool(attrs & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))


def scan_tree(root: Path, limits: FetchLimits, *, skip_dirs: frozenset[str] = frozenset({".git"})) -> tuple[int, int]:
    """Count files/bytes under ``root`` (excluding ``skip_dirs``) and enforce limits.

    Raises :class:`UnsafeArchiveError` if any symlink or reparse point is found.
    """
    files = 0
    total = 0
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        current = Path(dirpath)
        for name in list(dirnames):
            if name in skip_dirs and current == root:
                dirnames.remove(name)
                continue
            if _is_link_or_reparse(current / name):
                raise UnsafeArchiveError(f"Symbolic link not allowed: {(current / name).relative_to(root).as_posix()}")
        for name in filenames:
            p = current / name
            if _is_link_or_reparse(p):
                raise UnsafeArchiveError(f"Symbolic link not allowed: {p.relative_to(root).as_posix()}")
            files += 1
            total += p.stat().st_size
            if files > limits.max_files:
                raise SizeLimitError(f"Repository has more than {limits.max_files} files")
            if total > limits.max_extracted_bytes:
                raise SizeLimitError(f"Repository exceeds {limits.max_extracted_bytes} bytes")
    return files, total


# --------------------------------------------------------------------------- clone


def clone_repository(
    url: str,
    dest: Path,
    *,
    ref: str | None = None,
    limits: FetchLimits | None = None,
) -> FetchResult:
    """Validate ``url`` and shallow-clone it into ``dest`` (must be absent or empty).

    On any failure ``dest`` is left empty and a :class:`FetchError` is raised.
    """
    remote = validate_github_url(url)
    return _clone_into(remote, Path(dest), ref=ref, limits=limits or FetchLimits.from_settings(), source_url=url.strip())


def _clone_into(remote: str, dest: Path, *, ref: str | None, limits: FetchLimits, source_url: str) -> FetchResult:
    if dest.exists() and any(dest.iterdir()):
        raise CloneError(f"Destination is not empty: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        _git_clone(remote, dest, timeout=limits.clone_timeout_seconds, ref=ref)
        commit = _git_output(dest, "rev-parse", "HEAD")
        if not commit or not re.fullmatch(r"[0-9a-f]{40}([0-9a-f]{24})?", commit):
            raise CloneError("Could not determine the cloned commit hash")
        branch = _git_output(dest, "symbolic-ref", "--short", "-q", "HEAD") or ref
        files, total = scan_tree(dest, limits)
    except BaseException:
        _wipe(dest)
        raise
    return FetchResult(
        source_type="git", path=dest, file_count=files, total_bytes=total,
        source_url=source_url, branch=branch, commit=commit,
    )


def _wipe(dest: Path) -> None:
    """Best-effort removal of partial output, keeping ``dest`` itself."""
    try:
        if dest.is_dir():
            empty_dir(dest, dest)
    except Exception:
        pass


# --------------------------------------------------------------------------- ZIP

_WINDOWS_RESERVED = {
    "con", "prn", "aux", "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
}
_CHUNK = 64 * 1024


def _member_parts(name: str) -> tuple[str, ...]:
    """Validate a ZIP member name and return its safe relative path components."""
    if not name or "\x00" in name:
        raise UnsafeArchiveError("Archive entry with empty or NUL-containing name")
    normalized = name.replace("\\", "/")
    if normalized.startswith("/") or re.match(r"^[A-Za-z]:", normalized):
        raise UnsafeArchiveError(f"Absolute path in archive: {name!r}")
    parts = tuple(p for p in PurePosixPath(normalized).parts if p not in ("", "."))
    if not parts:
        raise UnsafeArchiveError(f"Invalid archive entry name: {name!r}")
    for part in parts:
        if part == "..":
            raise UnsafeArchiveError(f"Path traversal in archive: {name!r}")
        if ":" in part:
            raise UnsafeArchiveError(f"Invalid character ':' in archive entry: {name!r}")
        if any(ord(ch) < 0x20 for ch in part):
            raise UnsafeArchiveError(f"Control character in archive entry: {name!r}")
        if part.split(".")[0].lower() in _WINDOWS_RESERVED or part.endswith((" ", ".")):
            raise UnsafeArchiveError(f"Reserved or invalid file name in archive: {name!r}")
    return parts


def _is_symlink_entry(info: zipfile.ZipInfo) -> bool:
    mode = (info.external_attr >> 16) & 0xFFFF
    return stat.S_ISLNK(mode)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(_CHUNK), b""):
            h.update(block)
    return h.hexdigest()


@dataclass
class _PlannedEntry:
    info: zipfile.ZipInfo
    parts: tuple[str, ...]
    is_dir: bool


def validate_zip(zip_path: Path, limits: FetchLimits | None = None) -> list[_PlannedEntry]:
    """Check an archive against all safety rules without extracting anything."""
    limits = limits or FetchLimits.from_settings()
    zip_path = Path(zip_path)
    if not zip_path.is_file():
        raise InvalidArchiveError("Archive file not found")
    size = zip_path.stat().st_size
    if size == 0:
        raise InvalidArchiveError("Archive is empty")
    if size > limits.max_upload_bytes:
        raise SizeLimitError(f"Archive is {size} bytes; limit is {limits.max_upload_bytes}")
    if not zipfile.is_zipfile(zip_path):
        raise InvalidArchiveError("File is not a valid ZIP archive")

    try:
        with zipfile.ZipFile(zip_path) as zf:
            infos = zf.infolist()
    except (zipfile.BadZipFile, zipfile.LargeZipFile, OSError, ValueError, NotImplementedError) as exc:
        raise InvalidArchiveError(f"Corrupt or unsupported ZIP archive: {exc}") from exc

    if len(infos) > limits.max_files:
        raise SizeLimitError(f"Archive has {len(infos)} entries; limit is {limits.max_files}")

    planned: list[_PlannedEntry] = []
    seen: dict[str, bool] = {}  # case-folded path -> is_dir
    total = 0
    files = 0
    for info in infos:
        parts = _member_parts(info.filename)
        if _is_symlink_entry(info):
            raise UnsafeArchiveError(f"Symbolic link in archive: {info.filename!r}")
        if info.flag_bits & 0x1:
            raise UnsafeArchiveError(f"Encrypted archive entry: {info.filename!r}")
        is_dir = info.is_dir()
        key = "/".join(parts).casefold()
        if key in seen:
            if is_dir and seen[key]:
                continue  # repeated directory entry is harmless
            raise UnsafeArchiveError(f"Duplicate archive entry: {info.filename!r}")
        # A file may not share a path with a directory implied by another entry.
        for i in range(1, len(parts)):
            prefix = "/".join(parts[:i]).casefold()
            if seen.get(prefix) is False:
                raise UnsafeArchiveError(f"Archive entry conflicts with a file: {info.filename!r}")
            seen.setdefault(prefix, True)
        if not is_dir and seen.get(key) is True:
            raise UnsafeArchiveError(f"Archive entry conflicts with a directory: {info.filename!r}")
        seen[key] = is_dir

        if not is_dir:
            files += 1
            if info.file_size < 0 or info.compress_size < 0:
                raise InvalidArchiveError(f"Invalid sizes for entry {info.filename!r}")
            total += info.file_size
            if total > limits.max_extracted_bytes:
                raise SizeLimitError(f"Archive expands beyond {limits.max_extracted_bytes} bytes")
            if info.file_size >= limits.ratio_min_bytes:
                ratio = info.file_size / max(info.compress_size, 1)
                if ratio > limits.max_compression_ratio:
                    raise SizeLimitError(
                        f"Suspicious compression ratio {ratio:.0f}:1 for {info.filename!r} "
                        f"(limit {limits.max_compression_ratio:g}:1)"
                    )
        planned.append(_PlannedEntry(info=info, parts=parts, is_dir=is_dir))
    if files == 0:
        raise InvalidArchiveError("Archive contains no files")
    return planned


def extract_zip(zip_path: Path, dest: Path, limits: FetchLimits | None = None) -> FetchResult:
    """Validate and extract ``zip_path`` into ``dest`` (must be absent or empty).

    If the archive holds a single top-level directory (as GitHub "Download ZIP"
    archives do), ``FetchResult.path`` points at that directory. On any failure
    ``dest`` is left empty and a :class:`FetchError` is raised.
    """
    limits = limits or FetchLimits.from_settings()
    zip_path = Path(zip_path)
    dest = Path(dest)
    planned = validate_zip(zip_path, limits)
    if dest.exists() and any(dest.iterdir()):
        raise FetchError(f"Destination is not empty: {dest}")
    dest.mkdir(parents=True, exist_ok=True)
    dest_root = dest.resolve()

    try:
        files, total = _extract_planned(zip_path, planned, dest_root, limits)
        digest = _sha256(zip_path)
    except BaseException:
        _wipe(dest)
        raise

    tree_root = dest
    top = {e.parts[0] for e in planned}
    if len(top) == 1:
        only = dest / next(iter(top))
        if only.is_dir():
            tree_root = only
    return FetchResult(
        source_type="zip", path=tree_root, file_count=files, total_bytes=total,
        archive_sha256=digest,
    )


def _extract_planned(zip_path: Path, planned: list[_PlannedEntry], dest_root: Path, limits: FetchLimits) -> tuple[int, int]:
    total = 0
    files = 0
    try:
        with zipfile.ZipFile(zip_path) as zf:
            for entry in planned:
                target = dest_root.joinpath(*entry.parts)
                if not is_within(target, dest_root):  # defence in depth
                    raise UnsafeArchiveError(f"Archive entry escapes destination: {entry.info.filename!r}")
                if entry.is_dir:
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                if not is_within(target.parent, dest_root) or _is_link_or_reparse(target.parent):
                    raise UnsafeArchiveError(f"Archive entry escapes destination: {entry.info.filename!r}")
                written = 0
                with zf.open(entry.info) as src, open(target, "xb") as out:
                    while True:
                        block = src.read(_CHUNK)
                        if not block:
                            break
                        written += len(block)
                        total += len(block)
                        # Headers can lie: enforce limits on actual bytes produced.
                        if written > entry.info.file_size:
                            raise SizeLimitError(f"Entry {entry.info.filename!r} is larger than declared")
                        if total > limits.max_extracted_bytes:
                            raise SizeLimitError(f"Archive expands beyond {limits.max_extracted_bytes} bytes")
                        out.write(block)
                files += 1
    except FetchError:
        raise
    except (zipfile.BadZipFile, EOFError, zlib.error, NotImplementedError, ValueError) as exc:
        raise InvalidArchiveError(f"Corrupt archive: {exc}") from exc
    except FileExistsError as exc:
        raise UnsafeArchiveError(f"Duplicate archive entry: {exc.filename}") from exc
    except OSError as exc:
        raise InvalidArchiveError(f"Failed to extract archive: {exc.strerror or exc}") from exc
    return files, total


# --------------------------------------------------------------------------- workspace-level entry points


def fetch_github(workspace: Workspace, url: str, *, ref: str | None = None, limits: FetchLimits | None = None) -> FetchResult:
    """Clone ``url`` into ``workspace.repo_dir`` (reset first)."""
    remote = validate_github_url(url)  # validate before touching the workspace
    dest = workspace.reset_repo_dir()
    return _clone_into(remote, dest, ref=ref, limits=limits or FetchLimits.from_settings(), source_url=url.strip())


def fetch_zip(workspace: Workspace, zip_path: Path, *, limits: FetchLimits | None = None) -> FetchResult:
    """Extract ``zip_path`` into ``workspace.repo_dir`` (reset first)."""
    limits = limits or FetchLimits.from_settings()
    validate_zip(zip_path, limits)  # fail fast before touching the workspace
    dest = workspace.reset_repo_dir()
    return extract_zip(zip_path, dest, limits)
