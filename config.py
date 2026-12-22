"""
Application configuration loaded strictly from environment variables (.env).
"""

from datetime import timedelta
import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _get_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _get_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return int(value.strip())


def _resolve_path(env_name: str, default_rel: str) -> Path:
    raw = os.getenv(env_name, default_rel).strip()
    path = Path(raw)
    if not path.is_absolute():
        path = BASE_DIR / path
    return path


class BaseConfig:
    """Shared base configuration across environments."""

    BASE_DIR: Path = BASE_DIR
    SECRET_KEY: str = os.getenv("SECRET_KEY", "dev-insecure-key-change-in-env")
    WTF_CSRF_ENABLED: bool = _get_bool("WTF_CSRF_ENABLED", True)

    # Session security
    SESSION_LIFETIME_MINUTES: int = _get_int("SESSION_LIFETIME_MINUTES", 30)
    PERMANENT_SESSION_LIFETIME = timedelta(minutes=SESSION_LIFETIME_MINUTES)
    SESSION_COOKIE_HTTPONLY: bool = True
    SESSION_COOKIE_SAMESITE: str = "Lax"
    SESSION_COOKIE_SECURE: bool = False

    # MySQL 8 database settings
    DB_HOST: str = os.getenv("DB_HOST", "127.0.0.1")
    DB_PORT: int = _get_int("DB_PORT", 3306)
    DB_USER: str = os.getenv("DB_USER", "root")
    DB_PASSWORD: str = os.getenv("DB_PASSWORD", "")
    DB_NAME: str = os.getenv("DB_NAME", "brain_tumor_db")
    DB_POOL_SIZE: int = _get_int("DB_POOL_SIZE", 5)

    # Email / SMTP / Dev Mode
    MAIL_DEV_MODE: bool = _get_bool("MAIL_DEV_MODE", True)
    MAIL_SERVER: str = os.getenv("MAIL_SERVER", "smtp.gmail.com")
    MAIL_PORT: int = _get_int("MAIL_PORT", 587)
    MAIL_USE_TLS: bool = _get_bool("MAIL_USE_TLS", True)
    MAIL_USERNAME: str = os.getenv("MAIL_USERNAME", "")
    MAIL_PASSWORD: str = os.getenv("MAIL_PASSWORD", "")
    MAIL_DEFAULT_SENDER: str = os.getenv(
        "MAIL_DEFAULT_SENDER", "noreply@braintumor-research.local"
    )
    TOKEN_EXPIRATION_SECONDS: int = _get_int("TOKEN_EXPIRATION_SECONDS", 3600)

    # File upload & private storage directories (outside static/)
    MAX_CONTENT_LENGTH_MB: int = _get_int("MAX_CONTENT_LENGTH_MB", 16)
    MAX_CONTENT_LENGTH: int = MAX_CONTENT_LENGTH_MB * 1024 * 1024
    ALLOWED_EXTENSIONS: set[str] = {
        ext.strip().lower()
        for ext in os.getenv("ALLOWED_EXTENSIONS", "png,jpg,jpeg").split(",")
        if ext.strip()
    }

    UPLOAD_FOLDER: Path = _resolve_path("UPLOAD_FOLDER", "uploads/raw")
    PREPROCESSED_FOLDER: Path = _resolve_path(
        "PREPROCESSED_FOLDER", "uploads/preprocessed"
    )
    GRADCAM_FOLDER: Path = _resolve_path("GRADCAM_FOLDER", "uploads/gradcam")
    SEGMENTATION_FOLDER: Path = _resolve_path(
        "SEGMENTATION_FOLDER", "uploads/segmentation"
    )
    REPORTS_FOLDER: Path = _resolve_path("REPORTS_FOLDER", "uploads/reports")
    SAVED_MODELS_FOLDER: Path = _resolve_path("SAVED_MODELS_FOLDER", "saved_models")
    DATASET_FOLDER: Path = _resolve_path("DATASET_FOLDER", "dataset")
    LOG_FOLDER: Path = _resolve_path("LOG_FOLDER", "logs")

    # ML constants
    CLASS_NAMES: tuple[str, ...] = (
        "Glioma",
        "Meningioma",
        "No Tumor",
        "Pituitary Tumor",
    )
    IMAGE_TARGET_SIZE: tuple[int, int] = (224, 224)
    RESEARCH_DISCLAIMER: str = (
        "This system is a research prototype for academic purposes and does not "
        "replace professional medical diagnosis."
    )


class DevelopmentConfig(BaseConfig):
    DEBUG: bool = True
    TESTING: bool = False


class TestingConfig(BaseConfig):
    DEBUG: bool = False
    TESTING: bool = True
    WTF_CSRF_ENABLED: bool = False
    MAIL_DEV_MODE: bool = True


class ProductionConfig(BaseConfig):
    DEBUG: bool = False
    TESTING: bool = False
    SESSION_COOKIE_SECURE: bool = True

    @classmethod
    def validate(cls) -> None:
        if (
            not cls.SECRET_KEY
            or cls.SECRET_KEY == "dev-insecure-key-change-in-env"
            or cls.SECRET_KEY == "replace-with-a-64-char-random-secret-key"
        ):
            raise RuntimeError(
                "ProductionConfig requires a strong, unique SECRET_KEY in .env."
            )


config_by_name = {
    "development": DevelopmentConfig,
    "testing": TestingConfig,
    "production": ProductionConfig,
}
