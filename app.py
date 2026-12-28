"""
Flask Application Factory for Brain Tumor Detection and Classification Using Deep Learning.
Run directly via: python app.py
"""

from datetime import datetime
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path

from flask import Flask, flash, jsonify, redirect, render_template, request, session, url_for
from flask_bcrypt import Bcrypt
from flask_login import LoginManager, current_user, logout_user
from flask_wtf.csrf import CSRFProtect

from blueprints.admin_bp import admin_bp
from blueprints.auth_bp import auth_bp, load_user_by_id
from blueprints.history_bp import history_bp
from blueprints.main_bp import main_bp
from blueprints.patients_bp import patients_bp
from blueprints.prediction_bp import prediction_bp
from blueprints.preprocessing_bp import preprocessing_bp
from blueprints.reports_bp import reports_bp
from blueprints.segmentation_bp import segmentation_bp
from blueprints.upload_bp import upload_bp
from config import config_by_name
from utils.i18n import (
    SUPPORTED,
    class_desc,
    class_label,
    current_lang,
    format_date_localized,
    format_number_localized,
    load_translations,
    normalize_class_code,
    t,
)

bcrypt = Bcrypt()
login_manager = LoginManager()
csrf = CSRFProtect()


def _configure_logging(app: Flask) -> None:
    log_dir: Path = app.config["LOG_FOLDER"]
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "app.log"

    if not any(isinstance(h, RotatingFileHandler) for h in app.logger.handlers):
        handler = RotatingFileHandler(log_file, maxBytes=2_000_000, backupCount=5, encoding="utf-8")
        formatter = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
        )
        handler.setFormatter(formatter)
        handler.setLevel(logging.INFO)
        app.logger.addHandler(handler)
    app.logger.setLevel(logging.INFO)


def _ensure_directories(app: Flask) -> None:
    for key in (
        "UPLOAD_FOLDER",
        "PREPROCESSED_FOLDER",
        "GRADCAM_FOLDER",
        "SEGMENTATION_FOLDER",
        "REPORTS_FOLDER",
        "SAVED_MODELS_FOLDER",
        "LOG_FOLDER",
    ):
        Path(app.config[key]).mkdir(parents=True, exist_ok=True)


def create_app(config_name: str | None = None) -> Flask:
    """Create and configure the Flask application instance."""
    env_name = config_name or os.getenv("FLASK_ENV", "development")
    cfg_cls = config_by_name.get(env_name, config_by_name["development"])
    if env_name == "production" and hasattr(cfg_cls, "validate"):
        cfg_cls.validate()

    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.config.from_object(cfg_cls)

    _ensure_directories(app)
    _configure_logging(app)
    load_translations(force=True)

    bcrypt.init_app(app)
    app.extensions["bcrypt"] = bcrypt
    csrf.init_app(app)

    login_manager.init_app(app)
    login_manager.login_view = "auth.login"

    @login_manager.unauthorized_handler
    def handle_unauthorized():
        flash(t("flash.login_required"), "warning")
        return redirect(url_for("auth.login", next=request.path))

    login_manager.user_loader(load_user_by_id)

    @app.context_processor
    def inject_i18n():
        active_lang = current_lang()
        return {
            "t": t,
            "lang": active_lang,
            "languages": SUPPORTED,
            "class_label": class_label,
            "class_desc": class_desc,
            "normalize_class_code": normalize_class_code,
            "format_dt": format_date_localized,
            "format_num": format_number_localized,
            "xai_label": lambda m: (
                t("xai.attention_rollout")
                if m and "attention" in m.lower()
                else t("xai.gradcam")
            ),
        }

    @app.before_request
    def enforce_session_timeout():
        if current_user.is_authenticated:
            now_ts = datetime.utcnow().timestamp()
            last_ts = session.get("last_activity_ts")
            timeout_sec = int(app.config["SESSION_LIFETIME_MINUTES"]) * 60
            if last_ts is not None and (now_ts - float(last_ts)) > timeout_sec:
                logout_user()
                session.clear()
                flash(t("flash.session_expired"), "warning")
                return redirect(url_for("auth.login"))
            session["last_activity_ts"] = now_ts

    # Seed/ensure the env-configured admin (SEED_ADMIN_EMAIL/PASSWORD) so it
    # always exists verified on hosts with an ephemeral DB (Render free
    # SQLite resets on redeploy/restart). No-op when the vars are unset;
    # never block startup if seeding fails.
    try:
        from database import seed_admin_from_env

        seed_admin_from_env()
    except Exception:
        app.logger.exception("Admin seeding failed; continuing startup")

    @app.route("/health")
    def health():
        return jsonify({"status": "ok", "service": "brain-tumor-detection"})

    # Register all blueprints
    app.register_blueprint(main_bp)
    app.register_blueprint(auth_bp)
    app.register_blueprint(patients_bp)
    app.register_blueprint(upload_bp)
    app.register_blueprint(preprocessing_bp)
    app.register_blueprint(prediction_bp)
    app.register_blueprint(segmentation_bp)
    app.register_blueprint(history_bp)
    app.register_blueprint(reports_bp)
    app.register_blueprint(admin_bp)

    # Error handlers (400, 403, 404, 413, 500)
    @app.errorhandler(400)
    def bad_request(err):
        return (
            render_template(
                "errors/error.html",
                code=400,
                title=t("err.400_title"),
                message=t("err.400_msg"),
            ),
            400,
        )

    @app.errorhandler(403)
    def forbidden(err):
        return (
            render_template(
                "errors/error.html",
                code=403,
                title=t("err.403_title"),
                message=t("err.403_msg"),
            ),
            403,
        )

    @app.errorhandler(404)
    def not_found(err):
        return (
            render_template(
                "errors/error.html",
                code=404,
                title=t("err.404_title"),
                message=t("err.404_msg"),
            ),
            404,
        )

    @app.errorhandler(413)
    def payload_too_large(err):
        return (
            render_template(
                "errors/error.html",
                code=413,
                title=t("err.413_title"),
                message=t("err.413_msg", max_mb=app.config["MAX_CONTENT_LENGTH_MB"]),
            ),
            413,
        )

    @app.errorhandler(500)
    def internal_error(err):
        app.logger.exception("Unhandled 500 error: %s", err)
        return (
            render_template(
                "errors/error.html",
                code=500,
                title=t("err.500_title"),
                message=t("err.500_msg"),
            ),
            500,
        )

    return app


if __name__ == "__main__":
    application = create_app()
    host = os.getenv("FLASK_HOST", "0.0.0.0")
    port = int(os.getenv("PORT", os.getenv("FLASK_PORT", "5000")))
    application.run(host=host, port=port, debug=application.config["DEBUG"])
