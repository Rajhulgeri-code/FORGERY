"""Application configuration matching the paper's architecture and thresholds."""
from pathlib import Path
import secrets

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = BASE_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=str(BASE_DIR / ".env"), extra="ignore")

    APP_NAME: str = "VeriDoc Forensics — AI-Powered Banking Document Verification"
    MODEL_VERSION: str = "vit-hybrid-v1.0.0"

    # PostgreSQL primary, automatic SQLite fallback if PostgreSQL is not running
    DATABASE_URL: str = "postgresql+psycopg2://postgres:postgres@localhost:5432/forgery_db"
    SQLITE_FALLBACK_URL: str = f"sqlite:///{(ARTIFACTS_DIR / 'forgery.db').as_posix()}"

    # Token-based authentication (Section IV-B)
    SECRET_KEY: str = Field(default_factory=lambda: secrets.token_urlsafe(32))
    BANK_API_TOKEN: str = Field(default_factory=lambda: secrets.token_urlsafe(32))
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 720

    # Confidence-based routing thresholds (Section III-E & V-F: tau_l=0.28, tau_h=0.78)
    TAU_LOW: float = 0.28
    TAU_HIGH: float = 0.78
    CLASSIFICATION_CONF_THRESHOLD: float = 0.72
    OCR_CONF_THRESHOLD: float = 0.65

    # Paths
    ARTIFACTS_DIR: Path = ARTIFACTS_DIR
    UPLOADS_DIR: Path = ARTIFACTS_DIR / "uploads"
    MODELS_DIR: Path = ARTIFACTS_DIR / "models"
    EVAL_DIR: Path = ARTIFACTS_DIR / "evaluation"
    DATASET_DIR: Path = BASE_DIR / "dataset"

    TESSERACT_CMD: str = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

    # Document classes (7 banking categories from Section III-B)
    DOCUMENT_CLASSES: list[str] = [
        "PAN card",
        "Aadhaar card",
        "Cheque",
        "Bank statement",
        "Salary slip",
        "Loan application",
        "KYC form",
    ]


settings = Settings()
settings.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
settings.MODELS_DIR.mkdir(parents=True, exist_ok=True)
settings.EVAL_DIR.mkdir(parents=True, exist_ok=True)
