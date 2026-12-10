"""JWT authentication: bcrypt password hashing, python-jose tokens,
register / login / logout routes, and the `get_current_user` dependency."""
import uuid
from datetime import datetime, timedelta, timezone

import bcrypt
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from jose import JWTError, jwt

from app import db
from app.config import get_settings
from app.schemas import Token, UserCreate, UserOut

router = APIRouter(prefix="/api/auth", tags=["auth"])
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/auth/login")

# Compared against when the email is unknown, so login takes the same time either way.
_DUMMY_HASH = bcrypt.hashpw(b"timing-equaliser", bcrypt.gensalt()).decode()

_CREDENTIALS_ERROR = HTTPException(
    status_code=status.HTTP_401_UNAUTHORIZED,
    detail="Could not validate credentials",
    headers={"WWW-Authenticate": "Bearer"},
)


# ---------------------------------------------------------------- helpers

def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except ValueError:
        return False


def create_access_token(user_id: int, expires_minutes: int | None = None) -> tuple[str, int]:
    """Return (token, lifetime_seconds)."""
    settings = get_settings()
    minutes = settings.jwt_expire_minutes if expires_minutes is None else expires_minutes
    now = datetime.now(timezone.utc)
    claims = {
        "sub": str(user_id),
        "jti": uuid.uuid4().hex,
        "iat": now,
        "exp": now + timedelta(minutes=minutes),
    }
    token = jwt.encode(claims, settings.jwt_secret, algorithm=settings.jwt_algorithm)
    return token, minutes * 60


def decode_token(token: str) -> dict:
    settings = get_settings()
    try:
        claims = jwt.decode(token, settings.jwt_secret, algorithms=[settings.jwt_algorithm])
    except JWTError:
        raise _CREDENTIALS_ERROR
    if not claims.get("sub") or not claims.get("jti") or db.is_token_revoked(claims["jti"]):
        raise _CREDENTIALS_ERROR
    return claims


def get_current_claims(token: str = Depends(oauth2_scheme)) -> dict:
    return decode_token(token)


def get_current_user(claims: dict = Depends(get_current_claims)) -> dict:
    try:
        user = db.get_user_by_id(int(claims["sub"]))
    except ValueError:
        raise _CREDENTIALS_ERROR
    if user is None:
        raise _CREDENTIALS_ERROR
    return user


# ---------------------------------------------------------------- routes

@router.post("/register", response_model=UserOut, status_code=status.HTTP_201_CREATED)
def register(body: UserCreate) -> dict:
    if db.get_user_by_email(body.email):
        raise HTTPException(status.HTTP_409_CONFLICT, "Email already registered")
    return db.create_user(body.email, hash_password(body.password))


@router.post("/login", response_model=Token)
def login(form: OAuth2PasswordRequestForm = Depends()) -> Token:
    """OAuth2 password flow: send the email as `username`."""
    user = db.get_user_by_email(form.username.strip().lower())
    password_ok = verify_password(form.password, user["password_hash"] if user else _DUMMY_HASH)
    if not user or not password_ok:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "Incorrect email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token, lifetime = create_access_token(user["id"])
    return Token(access_token=token, expires_in=lifetime)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(claims: dict = Depends(get_current_claims)) -> None:
    """Revoke the current token; it is rejected from now until it expires."""
    db.revoke_token(claims["jti"], datetime.fromtimestamp(claims["exp"], tz=timezone.utc))


@router.get("/me", response_model=UserOut)
def me(user: dict = Depends(get_current_user)) -> dict:
    return user
