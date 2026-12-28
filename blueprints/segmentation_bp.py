"""
Segmentation & Grad-CAM / Attention Rollout combined view blueprint.
"""

from flask import Blueprint, current_app, flash, render_template, request
from flask_login import current_user, login_required

from database import execute_query
from models.model_registry import model_registry
from services.inference_service import run_segmentation
from utils.i18n import normalize_class_code, t
from utils.security import get_authorized_mri

segmentation_bp = Blueprint("segmentation", __name__, url_prefix="/segmentation")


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


@segmentation_bp.route("/", methods=["GET", "POST"])
@login_required
def index():
    mris = _get_accessible_mris()
    saved_dir = current_app.config["SAVED_MODELS_FOLDER"]
    unet_available = "unet" in model_registry.available_models(saved_dir)

    selected_mri_id = request.values.get("mri_id", type=int) or (mris[0]["id"] if mris else None)
    selected_mri = get_authorized_mri(selected_mri_id) if selected_mri_id else None

    latest_pred = (
        execute_query(
            "SELECT * FROM predictions WHERE mri_image_id = %s ORDER BY id DESC LIMIT 1",
            (selected_mri["id"],),
            fetch="one",
        )
        if selected_mri
        else None
    )
    seg_row = None

    if request.method == "POST":
        if not selected_mri:
            flash(t("pred.err_no_mri"), "danger")
        elif not unet_available:
            flash(t("seg.err_no_unet"), "warning")
        else:
            try:
                seg_row = run_segmentation(
                    mri_row=selected_mri,
                    latest_prediction=latest_pred,
                    requested_by=current_user.id,
                    base_dir=current_app.config["BASE_DIR"],
                    saved_models_dir=saved_dir,
                    seg_dir=current_app.config["SEGMENTATION_FOLDER"],
                )
                if seg_row["has_valid_mask"]:
                    msg = t(
                        "seg.valid_msg",
                        pixels=seg_row["tumor_area_pixels"],
                        pct=f"{float(seg_row['tumor_area_percent']):.2f}",
                    )
                    flash(msg, "success")
                elif latest_pred and normalize_class_code(latest_pred["predicted_class"]) == "notumor":
                    flash(t("seg.no_tumor_person"), "success")
                else:
                    flash(t("seg.no_valid_mask"), "warning")
            except Exception as exc:
                current_app.logger.exception("Segmentation failed: %s", exc)
                flash(str(exc), "danger")

    if seg_row is None and selected_mri is not None:
        seg_row = execute_query(
            "SELECT * FROM segmentation_results WHERE mri_image_id = %s ORDER BY id DESC LIMIT 1",
            (selected_mri["id"],),
            fetch="one",
        )

    return render_template(
        "segmentation.html",
        mris=mris,
        selected_mri=selected_mri,
        latest_pred=latest_pred,
        seg=seg_row,
        unet_available=unet_available,
        disclaimer=t("app.disclaimer"),
    )
