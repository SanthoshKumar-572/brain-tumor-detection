"""
MRI Upload blueprint: multi-file upload, extension + Pillow content validation,
random stored filenames, blur/brightness/resolution quality check, and upload history.
"""

import json

from flask import Blueprint, current_app, flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required

from database import execute_query
from preprocessing.image_preprocessing import compute_image_quality, translate_quality_notes
from utils.i18n import t
from utils.security import get_authorized_patient, validate_and_save_image

upload_bp = Blueprint("upload", __name__, url_prefix="/upload")


def _get_user_patients():
    if current_user.role == "admin":
        return execute_query(
            "SELECT id, patient_id, full_name FROM patients ORDER BY created_at DESC",
            fetch="all",
        )
    return execute_query(
        "SELECT id, patient_id, full_name FROM patients WHERE user_id = %s ORDER BY created_at DESC",
        (current_user.id,),
        fetch="all",
    )


@upload_bp.route("/", methods=["GET", "POST"])
@login_required
def upload_mri():
    patients = _get_user_patients()

    if request.method == "POST":
        patient_db_id = request.form.get("patient_db_id", type=int)
        scan_date = request.form.get("scan_date", "").strip() or None
        files = request.files.getlist("mri_files")

        if not patient_db_id:
            flash(t("upload.err_select_patient"), "danger")
            return redirect(url_for("upload.upload_mri"))

        patient = get_authorized_patient(patient_db_id)
        valid_files = [f for f in files if f and f.filename]
        if not valid_files:
            flash(t("upload.err_no_files"), "danger")
            return redirect(url_for("upload.upload_mri"))

        saved_count = 0
        errors: list[str] = []

        for file_storage in valid_files:
            ok, result = validate_and_save_image(
                file_storage, current_app.config["UPLOAD_FOLDER"]
            )
            if not ok:
                errors.append(f"{file_storage.filename}: {result}")
                continue

            quality = compute_image_quality(result["abs_path"])
            mri_id = execute_query(
                """
                INSERT INTO mri_images (
                    patient_db_id, uploaded_by, original_filename, stored_filename,
                    file_path, file_size_bytes, mime_type, width, height,
                    blur_score, brightness_score, quality_status, quality_notes, scan_date
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    patient["id"],
                    current_user.id,
                    result["original_filename"],
                    result["stored_filename"],
                    result["file_path"],
                    result["file_size_bytes"],
                    result["mime_type"],
                    quality["width"] or result["width"],
                    quality["height"] or result["height"],
                    quality["blur_score"],
                    quality["brightness_score"],
                    quality["quality_status"],
                    quality["quality_notes"],
                    scan_date,
                ),
                fetch="lastrowid",
                commit=True,
            )

            execute_query(
                """
                INSERT INTO patient_history (
                    patient_db_id, mri_image_id, created_by, event_type, summary, details_json
                )
                VALUES (%s, %s, %s, 'UPLOAD', %s, %s)
                """,
                (
                    patient["id"],
                    mri_id,
                    current_user.id,
                    f"Uploaded MRI '{result['original_filename']}' (Quality: {quality['quality_status']})",
                    json.dumps(quality),
                ),
                fetch="none",
                commit=True,
            )
            saved_count += 1

        if saved_count:
            flash(
                t("upload.flash_success", count=saved_count, code=patient["patient_id"]),
                "success",
            )
        if errors:
            for err in errors:
                flash(err, "danger")
        return redirect(url_for("upload.upload_mri"))

    if current_user.role == "admin":
        uploads = execute_query(
            """
            SELECT m.*, p.patient_id AS patient_code, p.full_name AS patient_name
            FROM mri_images m
            JOIN patients p ON p.id = m.patient_db_id
            ORDER BY m.created_at DESC
            LIMIT 30
            """,
            fetch="all",
        )
    else:
        uploads = execute_query(
            """
            SELECT m.*, p.patient_id AS patient_code, p.full_name AS patient_name
            FROM mri_images m
            JOIN patients p ON p.id = m.patient_db_id
            WHERE p.user_id = %s
            ORDER BY m.created_at DESC
            LIMIT 30
            """,
            (current_user.id,),
            fetch="all",
        )

    for u in uploads:
        u["translated_notes"] = translate_quality_notes(u.get("quality_notes"))

    return render_template("upload.html", patients=patients, uploads=uploads)
