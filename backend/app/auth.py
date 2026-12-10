"""Token-based authentication for Bank API integrations and Reviewer sessions (Section IV-B)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Callable, Dict, Optional

from fastapi import Depends, Header, HTTPException, Query, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jose import JWTError, jwt

from backend.app.config import settings


security = HTTPBearer(auto_error=False)

# Pre-configured demo reviewer accounts (no real customer data)
REVIEWER_USERS: Dict[str, Dict[str, str]] = {
    "senior.reviewer@veridoc.bank": {
        "password": "reviewer123",
        "name": "Dr. Ananya Kulkarni (Senior Reviewer)",
        "role": "SENIOR_REVIEWER",
    },
    "compliance.officer@veridoc.bank": {
        "password": "officer123",
        "name": "Vikram Deshmukh (Compliance Officer)",
        "role": "COMPLIANCE_OFFICER",
    },
    "loan.ops@veridoc.bank": {
        "password": "loanops123",
        "name": "Automated Loan Origination Platform",
        "role": "BANK_INTEGRATION",
    },
}
VALID_ROLES = {"SENIOR_REVIEWER", "COMPLIANCE_OFFICER", "BANK_INTEGRATION"}


def create_access_token(subject: str, name: str, role: str) -> str:
    expire = datetime.now(timezone.utc) + timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    payload = {"sub": subject, "name": name, "role": role, "exp": expire}
    return jwt.encode(payload, settings.SECRET_KEY, algorithm=settings.ALGORITHM)


def verify_token_string(token: str) -> Dict[str, str]:
    if token == settings.BANK_API_TOKEN:
        return {
            "sub": "bank-platform-api",
            "name": "Core Banking Platform Integration",
            "role": "BANK_INTEGRATION",
        }
    try:
        payload = jwt.decode(token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM])
        sub = payload.get("sub")
        if not sub:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid authentication token.")
        role = str(payload.get("role", "REVIEWER"))
        if role not in VALID_ROLES:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid authentication role.")
        return {
            "sub": str(sub),
            "name": str(payload.get("name", sub)),
            "role": role,
        }
    except JWTError as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token.") from exc


def get_current_actor(
    creds: Optional[HTTPAuthorizationCredentials] = Depends(security),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    token_q: Optional[str] = Query(default=None, alias="token"),
) -> Dict[str, str]:
    token = None
    if creds and creds.credentials:
        token = creds.credentials
    elif x_api_key:
        token = x_api_key
    elif token_q:
        token = token_q

    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Bearer token or X-API-Key header.",
        )
    return verify_token_string(token)


def require_roles(*allowed_roles: str) -> Callable:
    def role_dependency(actor: Dict[str, str] = Depends(get_current_actor)) -> Dict[str, str]:
        if actor["role"] not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Your account does not have permission to perform this action.",
            )
        return actor

    return role_dependency
