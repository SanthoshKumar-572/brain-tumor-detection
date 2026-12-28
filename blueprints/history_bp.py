"""
Patient prediction history & longitudinal previous-vs-current scan comparison blueprint.
"""

from flask import Blueprint, current_app, render_template, request
from flask_login import current_user, login_required

from database import execute_query
from utils.i18n import t
from utils.security import get_authorized_patient

history_bp = Blueprint("history", __name__, url_prefix="/history")


@history_bp.route("/")
@login_required
def index():
    if current_user.role == "admin":
        patients = execute_query(
            "SELECT id, patient_id, full_name, age, gender, created_at FROM patients ORDER BY created_at DESC",
            fetch="all",
        )
    else:
        patients = execute_query(
            "SELECT id, patient_id, full_name, age, gender, created_at FROM patients WHERE user_id = %s ORDER BY created_at DESC",
            (current_user.id,),
            fetch="all",
        )

    # Default: show ENTIRE history (all patients). Filter is optional.
    patient_db_id = request.args.get("patient_db_id", type=int)
    selected_patient = get_authorized_patient(patient_db_id) if patient_db_id else None

    history_rows = []
    predictions = []
    current_pred = None
    previous_pred = None
    current_seg = None
    previous_seg = None

    if selected_patient:
        history_rows = execute_query(
            """
            SELECT h.*, m.original_filename
            FROM patient_history h
            LEFT JOIN mri_images m ON m.id = h.mri_image_id
            WHERE h.patient_db_id = %s
            ORDER BY h.created_at DESC
            """,
            (selected_patient["id"],),
            fetch="all",
        )
        predictions = execute_query(
            """
            SELECT pr.*, m.original_filename, m.id AS mri_id
            FROM predictions pr
            JOIN mri_images m ON m.id = pr.mri_image_id
            WHERE pr.patient_db_id = %s
            ORDER BY pr.created_at DESC
            """,
            (selected_patient["id"],),
            fetch="all",
        )
        if predictions:
            current_pred = predictions[0]
            current_seg = execute_query(
                "SELECT * FROM segmentation_results WHERE mri_image_id = %s ORDER BY id DESC LIMIT 1",
                (current_pred["mri_image_id"],),
                fetch="one",
            )
            if len(predictions) > 1:
                previous_pred = predictions[1]
                previous_seg = execute_query(
                    "SELECT * FROM segmentation_results WHERE mri_image_id = %s ORDER BY id DESC LIMIT 1",
                    (previous_pred["mri_image_id"],),
                    fetch="one",
                )

    # Entire history grouped by patient (used when no filter selected)
    all_patients_data = []
    if not selected_patient and patients:
        ids = [p["id"] for p in patients]
        placeholders = ",".join(["%s"] * len(ids))
        all_preds = execute_query(
            f"""
            SELECT pr.*, m.original_filename, m.id AS mri_id
            FROM predictions pr
            JOIN mri_images m ON m.id = pr.mri_image_id
            WHERE pr.patient_db_id IN ({placeholders})
            ORDER BY pr.created_at DESC
            """,
            tuple(ids),
            fetch="all",
        ) or []
        all_hist = execute_query(
            f"""
            SELECT h.*, m.original_filename
            FROM patient_history h
            LEFT JOIN mri_images m ON m.id = h.mri_image_id
            WHERE h.patient_db_id IN ({placeholders})
            ORDER BY h.created_at DESC
            """,
            tuple(ids),
            fetch="all",
        ) or []
        for pat in patients:
            all_patients_data.append({
                "patient": pat,
                "predictions": [r for r in all_preds if r["patient_db_id"] == pat["id"]],
                "history_rows": [r for r in all_hist if r["patient_db_id"] == pat["id"]],
            })

    return render_template(
        "history.html",
        all_patients_data=all_patients_data,
        patients=patients,
        selected_patient=selected_patient,
        history_rows=history_rows,
        predictions=predictions,
        current_pred=current_pred,
        previous_pred=previous_pred,
        current_seg=current_seg,
        previous_seg=previous_seg,
        disclaimer=t("app.disclaimer"),
    )
