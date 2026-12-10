"""Evaluation & benchmark results endpoint (Section V)."""
from __future__ import annotations

import json

from fastapi import APIRouter, Depends

from backend.app.auth import require_roles
from backend.app.config import settings

router = APIRouter(prefix="/api/v1/evaluation", tags=["Evaluation"])


def _read_json(path):
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


@router.get("/summary")
def get_evaluation_summary(actor: dict = Depends(require_roles("COMPLIANCE_OFFICER"))):
    cls_res = _read_json(settings.EVAL_DIR / "classification_results.json")
    forg_res = _read_json(settings.EVAL_DIR / "forgery_results.json")
    sys_res = _read_json(settings.EVAL_DIR / "system_results.json")
    return {
        "classification": cls_res,
        "forgery": forg_res,
        "system": sys_res,
    }
