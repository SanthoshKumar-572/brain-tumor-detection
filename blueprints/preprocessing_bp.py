"""
Preprocessing & Training-Only Augmentation Preview blueprint.
"""

import json

from flask import Blueprint, current_app, flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required

from database import execute_query
from preprocessing.data_augmentation import generate_augmentation_preview
from preprocessing.image_preprocessing import preprocess_mri_image
from utils.i18n import t
from utils.security import get_authorized_mri

preprocessing_bp = Blueprint("preprocessing", __name__, url_prefix="/preprocessing")


def _get_accessible_mris():
    if current_user.role == "admin":
        return execute_query(
            """
            SELECT m.*, p.patient_id AS patient_code, p.full_name AS patient_name
            FROM mri_images m
            JOIN patients p ON p.id = m.patient_db_id
            ORDER BY m.created_at DESC
            LIMIT 40
            """,
            fetch="all",
        )
    return execute_query(
        """
        SELECT m.*, p.patient_id AS patient_code, p.full_name AS patient_name
        FROM mri_images m
        JOIN patients p ON p.id = m.patient_db_id
        WHERE p.user_id = %s
        ORDER BY m.created_at DESC
        LIMIT 40
        """,
        (current_user.id,),
        fetch="all",
    )


@preprocessing_bp.route("/", methods=["GET", "POST"])
@login_required
def index():
    mris = _get_accessible_mris()
    selected_mri_id = request.values.get("mri_id", type=int) or (mris[0]["id"] if mris else None)
    selected_mri = get_authorized_mri(selected_mri_id) if selected_mri_id else None
    prep_stats = None
    aug_previews = []

    if request.method == "POST" and selected_mri is not None:
        action = request.form.get("action", "preprocess")
        base_dir = current_app.config["BASE_DIR"]
        raw_abs = base_dir / selected_mri["file_path"]

        if action == "preprocess":
            apply_denoise = request.form.get("apply_denoise") == "on"
            apply_clahe = request.form.get("apply_clahe") == "on"
            brightness_delta = request.form.get("brightness_delta", type=int) or 0
            brightness_delta = max(-80, min(80, brightness_delta))

            out_name = f"prep_{selected_mri['id']}_{selected_mri['stored_filename']}.png"
            dst_abs = current_app.config["PREPROCESSED_FOLDER"] / out_name
            prep_stats = preprocess_mri_image(
                src_path=raw_abs,
                dst_path=dst_abs,
                target_size=current_app.config["IMAGE_TARGET_SIZE"],
                apply_denoise=apply_denoise,
                apply_clahe=apply_clahe,
                brightness_delta=brightness_delta,
            )
            rel_prep = str(dst_abs.relative_to(base_dir)).replace("\\", "/")
            execute_query(
                "UPDATE mri_images SET preprocessed_path = %s WHERE id = %s",
                (rel_prep, selected_mri["id"]),
                fetch="none",
                commit=True,
            )
            execute_query(
                """
                INSERT INTO patient_history (
                    patient_db_id, mri_image_id, created_by, event_type, summary, details_json
                )
                VALUES (%s, %s, %s, 'PREPROCESS', %s, %s)
                """,
                (
                    selected_mri["patient_db_id"],
                    selected_mri["id"],
                    current_user.id,
                    f"Preprocessed MRI (Denoise={apply_denoise}, CLAHE={apply_clahe}, Brightness={brightness_delta:+d})",
                    json.dumps(prep_stats),
                ),
                fetch="none",
                commit=True,
            )
            selected_mri = get_authorized_mri(selected_mri["id"])
            flash(t("prep.flash_done"), "success")
        elif action == "augment_preview":
            aug_previews = generate_augmentation_preview(
                raw_abs, count=6, target_size=current_app.config["IMAGE_TARGET_SIZE"]
            )
            flash(t("prep.flash_aug"), "info")

    if selected_mri and not aug_previews and request.args.get("preview_aug") == "1":
        raw_abs = current_app.config["BASE_DIR"] / selected_mri["file_path"]
        aug_previews = generate_augmentation_preview(
            raw_abs, count=6, target_size=current_app.config["IMAGE_TARGET_SIZE"]
        )

    return render_template(
        "preprocessing.html",
        mris=mris,
        selected_mri=selected_mri,
        prep_stats=prep_stats,
        aug_previews=aug_previews,
    )
