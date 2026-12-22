"""
Security utilities: role-based access decorators, ownership checks,
signed expiring tokens, and safe filename/image validation helpers.
"""

from functools import wraps
from pathlib import Path
from typing import Callable
import uuid

from flask import abort, current_app, flash, redirect, url_for
from flask_login import current_user
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer
from PIL import Image, UnidentifiedImageError
from werkzeug.utils import secure_filename

from database import execute_query
from utils.i18n import t


def role_required(*roles: str) -> Callable:
    """Restrict a route to authenticated users whose role matches one of `roles`."""

    def decorator(view_func: Callable) -> Callable:
        @wraps(view_func)
        def wrapped(*args, **kwargs):
            if not current_user.is_authenticated:
                return redirect(url_for("auth.login"))
            if current_user.role not in roles:
                abort(403)
            return view_func(*args, **kwargs)

        return wrapped

    return decorator


def generate_token(email: str, salt: str) -> str:
    """Create a timed URL-safe token for email verification or password reset."""
    serializer = URLSafeTimedSerializer(current_app.config["SECRET_KEY"])
    return serializer.dumps(email.strip().lower(), salt=salt)


def verify_token(token: str, salt: str, max_age: int) -> str | None:
    """Validate a timed token; return the embedded email or None if invalid/expired."""
    serializer = URLSafeTimedSerializer(current_app.config["SECRET_KEY"])
    try:
        return serializer.loads(token, salt=salt, max_age=max_age)
    except (SignatureExpired, BadSignature):
        return None


def get_authorized_patient(patient_db_id: int) -> dict:
    """
    Fetch a patient row by primary key, enforcing user ownership unless current_user is admin.
    Aborts 404 if missing, 403 if owned by another user.
    """
    patient = execute_query(
        "SELECT * FROM patients WHERE id = %s",
        (patient_db_id,),
        fetch="one",
    )
    if not patient:
        abort(404)
    if current_user.role != "admin" and int(patient["user_id"]) != int(current_user.id):
        abort(403)
    return patient


def get_authorized_mri(mri_image_id: int) -> dict:
    """Fetch an MRI record joined with its patient, enforcing ownership or admin role."""
    row = execute_query(
        """
        SELECT m.*, p.user_id AS patient_owner_id, p.patient_id AS patient_code,
               p.full_name AS patient_name, p.age, p.gender
        FROM mri_images m
        JOIN patients p ON p.id = m.patient_db_id
        WHERE m.id = %s
        """,
        (mri_image_id,),
        fetch="one",
    )
    if not row:
        abort(404)
    if current_user.role != "admin" and int(row["patient_owner_id"]) != int(current_user.id):
        abort(403)
    return row


def allowed_extension(filename: str) -> bool:
    """Check whether filename has an allowed image extension."""
    if "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in current_app.config["ALLOWED_EXTENSIONS"]


def validate_and_save_image(file_storage, dest_dir: Path) -> tuple[bool, dict | str]:
    """
    Validate extension, real image content via Pillow verify()+load(), and save
    with a random UUID filename using secure_filename sanitization.
    """
    raw_name = file_storage.filename or ""
    safe_original = secure_filename(raw_name)
    if not safe_original or not allowed_extension(safe_original):
        return False, t("upload.err_bad_ext")

    ext = safe_original.rsplit(".", 1)[1].lower()
    stream = file_storage.stream
    stream.seek(0, 2)
    size_bytes = stream.tell()
    stream.seek(0)

    if size_bytes == 0:
        return False, t("upload.err_empty")

    max_bytes = current_app.config["MAX_CONTENT_LENGTH"]
    if size_bytes > max_bytes:
        return False, t("upload.err_too_large", max_mb=current_app.config["MAX_CONTENT_LENGTH_MB"])

    try:
        with Image.open(stream) as img:
            img.verify()
        stream.seek(0)
        with Image.open(stream) as img:
            img.load()
            width, height = img.size
            img_format = (img.format or ext).upper()
    except (UnidentifiedImageError, OSError, SyntaxError):
        return False, t("upload.err_corrupt")

    if img_format not in {"JPEG", "PNG"}:
        return False, t("upload.err_format", fmt=img_format)

    dest_dir.mkdir(parents=True, exist_ok=True)
    stored_filename = f"{uuid.uuid4().hex}.{ext}"
    dest_path = dest_dir / stored_filename

    stream.seek(0)
    file_storage.save(dest_path)

    mime_type = "image/png" if img_format == "PNG" else "image/jpeg"
    return True, {
        "original_filename": safe_original,
        "stored_filename": stored_filename,
        "file_path": str(dest_path.relative_to(current_app.config["BASE_DIR"])).replace("\\", "/"),
        "abs_path": dest_path,
        "file_size_bytes": size_bytes,
        "mime_type": mime_type,
        "width": width,
        "height": height,
    }
