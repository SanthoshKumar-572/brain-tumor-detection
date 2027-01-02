"""
Patient prediction history & longitudinal previous-vs-current scan comparison blueprint.
Search by patient name/code and pagination (20 patients / 20 events per page)
so the page stays fast and simple with many patients.
"""

import math
import re

from flask import Blueprint, render_template, request
from flask_login import current_user, login_required

from database import execute_query
from utils.i18n import t
from utils.security import get_authorized_patient

history_bp = Blueprint("history", __name__, url_prefix="/history")

PER_PAGE = 20


@history_bp.route("/")
@login_required
def index():
    # Search text: keep it simple/safe for LIKE (letters, digits, space, -)
    q = re.sub(r"[^\w \-]", "", request.args.get("q", ""), flags=re.UNICODE).replace("_", " ").strip()
    page = max(1, request.args.get("page", type=int) or 1)

    where = []
    params: list = []
    if current_user.role != "admin":
        where.append("user_id = %s")
        params.append(current_user.id)
    if q:
        where.append("(full_name LIKE %s OR patient_id LIKE %s)")
        params.extend([f"%{q}%", f"%{q}%"])
    where_sql = (" WHERE " + " AND ".join(where)) if where else ""

    total_patients = (
        execute_query(
            f"SELECT COUNT(*) AS c FROM patients{where_sql}",
            tuple(params),
            fetch="one",
        )
        or {"c": 0}
    )["c"]
    total_pages = max(1, math.ceil(total_patients / PER_PAGE))
    page = min(page, total_pages)

    # Dropdown: light list of matching patients (id/code/name only)
    dropdown_patients = execute_query(
        f"SELECT id, patient_id, full_name FROM patients{where_sql} ORDER BY created_at DESC",
        tuple(params),
        fetch="all",
    ) or []

    # Page of patients shown as history cards
    patients = execute_query(
        f"""
        SELECT id, patient_id, full_name, age, gender, created_at
        FROM patients{where_sql}
        ORDER BY created_at DESC
        LIMIT {PER_PAGE} OFFSET {(page - 1) * PER_PAGE}
        """,
        tuple(params),
        fetch="all",
    ) or []

    # Default: show ENTIRE history (all patients). Filter is optional.
    patient_db_id = request.args.get("patient_db_id", type=int)
    selected_patient = get_authorized_patient(patient_db_id) if patient_db_id else None

    history_rows = []
    predictions = []
    current_pred = None
    previous_pred = None
    current_seg = None
    previous_seg = None
    hist_total_pages = 1

    if selected_patient:
        hist_total = (
            execute_query(
                "SELECT COUNT(*) AS c FROM patient_history WHERE patient_db_id = %s",
                (selected_patient["id"],),
                fetch="one",
            )
            or {"c": 0}
        )["c"]
        hist_total_pages = max(1, math.ceil(hist_total / PER_PAGE))
        page = min(page, hist_total_pages)
        history_rows = execute_query(
            f"""
            SELECT h.*, m.original_filename
            FROM patient_history h
            LEFT JOIN mri_images m ON m.id = h.mri_image_id
            WHERE h.patient_db_id = %s
            ORDER BY h.created_at DESC
            LIMIT {PER_PAGE} OFFSET {(page - 1) * PER_PAGE}
            """,
            (selected_patient["id"],),
            fetch="all",
        ) or []
        predictions = execute_query(
            """
            SELECT pr.*, m.original_filename, m.id AS mri_id
            FROM predictions pr
            JOIN mri_images m ON m.id = pr.mri_image_id
            WHERE pr.patient_db_id = %s
            ORDER BY pr.created_at DESC
            LIMIT 20
            """,
            (selected_patient["id"],),
            fetch="all",
        ) or []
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
            LIMIT 500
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
            LIMIT 500
            """,
            tuple(ids),
            fetch="all",
        ) or []
        for pat in patients:
            pat_preds = [r for r in all_preds if r["patient_db_id"] == pat["id"]]
            pat_hist = [r for r in all_hist if r["patient_db_id"] == pat["id"]]
            all_patients_data.append({
                "patient": pat,
                "predictions": pat_preds[:10],
                "predictions_total": len(pat_preds),
                "history_rows": pat_hist[:10],
                "history_total": len(pat_hist),
            })

    return render_template(
        "history.html",
        all_patients_data=all_patients_data,
        patients=patients,
        dropdown_patients=dropdown_patients,
        selected_patient=selected_patient,
        history_rows=history_rows,
        predictions=predictions,
        current_pred=current_pred,
        previous_pred=previous_pred,
        current_seg=current_seg,
        previous_seg=previous_seg,
        q=q,
        page=page,
        total_pages=hist_total_pages if selected_patient else total_pages,
        total_patients=total_patients,
        disclaimer=t("app.disclaimer"),
    )
