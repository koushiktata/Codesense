"""Repository routes:
POST /api/repository/ingest           start ingestion (Git URL or ZIP upload) as a background task
GET  /api/repository                  list the caller's repositories
GET  /api/repository/{repo_id}/status ingestion status from SQLite
GET  /api/repository/{repo_id}/results saved chat / analyze / test-generation results
"""
import ipaddress
import uuid
from urllib.parse import urlsplit

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile, status

from app import db
from app.auth import get_current_user
from app.config import get_settings
from app.schemas import IngestResponse, RepoStatus
from app.services import run_ingestion

router = APIRouter(prefix="/api/repository", tags=["repository"])

_CHUNK = 1024 * 1024
_ZIP_MAGIC = (b"PK\x03\x04", b"PK\x05\x06")  # local file header, empty archive


def validate_git_url(url: str) -> str:
    """Allow only public https URLs, so the server can't be pointed at local files or internal hosts."""
    url = url.strip()
    if len(url) > 500:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Git URL is too long")
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Git URL must be an https:// URL")
    if parts.username or parts.password:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Git URL must not contain credentials")
    host = parts.hostname.lower()
    if host == "localhost" or host.endswith((".localhost", ".local", ".internal")):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Git URL must point to a public host")
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None
    if ip is not None and not ip.is_global:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Git URL must point to a public host")
    return url


async def save_zip_upload(upload: UploadFile, repo_id: str) -> str:
    """Stream the upload to disk with a size cap. Extraction (and its safety checks) happens in the pipeline."""
    settings = get_settings()
    if not (upload.filename or "").lower().endswith(".zip"):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Upload must be a .zip file")
    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    dest = settings.uploads_dir / f"{repo_id}.zip"
    size = 0
    try:
        with dest.open("wb") as out:
            first = await upload.read(_CHUNK)
            if not first.startswith(_ZIP_MAGIC):
                raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "File is not a valid ZIP archive")
            chunk = first
            while chunk:
                size += len(chunk)
                if size > settings.max_upload_bytes:
                    raise HTTPException(
                        status.HTTP_413_CONTENT_TOO_LARGE,
                        f"ZIP exceeds the {settings.max_upload_mb} MB limit",
                    )
                out.write(chunk)
                chunk = await upload.read(_CHUNK)
    except BaseException:
        dest.unlink(missing_ok=True)
        raise
    return str(dest)


def get_owned_repository(repo_id: str, user: dict) -> dict:
    repo = db.get_repository(repo_id)
    if repo is None or repo["owner_id"] != user["id"]:  # same response either way: don't leak other users' repo ids
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Repository not found")
    return repo


@router.post("/ingest", response_model=IngestResponse, status_code=status.HTTP_202_ACCEPTED)
async def ingest(
    background: BackgroundTasks,
    git_url: str | None = Form(default=None, description="Public https Git URL"),
    file: UploadFile | None = File(default=None, description="ZIP archive of the repository"),
    user: dict = Depends(get_current_user),
) -> IngestResponse:
    """Send exactly one of `git_url` or `file` (multipart form). Returns immediately; poll the status endpoint."""
    has_url = bool(git_url and git_url.strip())
    has_file = file is not None and bool(file.filename)
    if has_url == has_file:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Provide exactly one of git_url or file")

    repo_id = uuid.uuid4().hex
    if has_url:
        source_type, source = "git", validate_git_url(git_url)
    else:
        source_type, source = "zip", await save_zip_upload(file, repo_id)

    db.create_repository(repo_id, user["id"], source_type, source)
    background.add_task(run_ingestion, repo_id, source_type, source)
    return IngestResponse(repo_id=repo_id, status="queued")


@router.get("", response_model=list[RepoStatus])
def list_repositories(user: dict = Depends(get_current_user)) -> list[dict]:
    return db.list_repositories(user["id"])


@router.get("/{repo_id}/status", response_model=RepoStatus)
def repository_status(repo_id: str, user: dict = Depends(get_current_user)) -> dict:
    return get_owned_repository(repo_id, user)


@router.get("/{repo_id}/results")
def repository_results(repo_id: str, limit: int = 20, user: dict = Depends(get_current_user)) -> list[dict]:
    get_owned_repository(repo_id, user)
    return db.list_results(repo_id, user["id"], limit=max(1, min(limit, 100)))
