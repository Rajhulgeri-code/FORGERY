"""Authentication endpoints for reviewer dashboard and bank API clients."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from backend.app.auth import REVIEWER_USERS, create_access_token, get_current_actor
from backend.app.schemas import TokenRequest, TokenResponse

router = APIRouter(prefix="/api/v1/auth", tags=["Authentication"])


@router.post("/token", response_model=TokenResponse)
def login_for_access_token(req: TokenRequest):
    user = REVIEWER_USERS.get(req.username)
    if not user or user["password"] != req.password:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid reviewer credentials.",
        )
    token = create_access_token(subject=req.username, name=user["name"], role=user["role"])
    return TokenResponse(
        access_token=token,
        reviewer_name=user["name"],
        role=user["role"],
    )


@router.get("/me")
def get_me(actor: dict = Depends(get_current_actor)):
    return actor
