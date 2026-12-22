"""
ReportLab PDF generation & download blueprint built strictly from saved DB records.
"""

import json
from pathlib import Path
import uuid

from flask import (
    Blueprint,
    abort,
    current_app,
    flash,
    redirect,
    render_template,
    request,
    send_file,
    url_for,
)
from flask_login import current_user, login_required

from database import execute_query
from reports.pdf_generator import generate_patient_pdf_report
from utils.i18n import current_lang, t
from utils.security import get_authorized_mri

reports_bp = Blueprint("reports", __name__, url_prefix="/reports")


@reports_bp.route("/", methods=["GET", "POST"])
@login_required
def index():
    if current_user.role == "admin":
        mris = execute_query(
            """
            SELECT m.*, p.patient_id AS patient_code, p.full_name AS patient_name
            FROM mri_images m
            JOIN patients p ON p.id = m.patient_db_id
            ORDER BY m.created_at DESC
            LIMIT 40
            """,
            fetch="all",
        )
        generated_reports = execute_query(
            """
            SELECT h.*, p.patient_id AS patient_code, p.full_name AS patient_name
            FROM patient_history h
            JOIN patients p ON p.id = h.patient_db_id
            WHERE h.event_type = 'REPORT_GENERATED' AND h.report_path IS NOT NULL
            ORDER BY h.created_at DESC
            LIMIT 30
            """,
            fetch="all",
        )
    else:
        mris = execute_query(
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
        generated_reports = execute_query(
            """
            SELECT h.*, p.patient_id AS patient_code, p.full_name AS patient_name
            FROM patient_history h
            JOIN patients p ON p.id = h.patient_db_id
            WHERE p.user_id = %s AND h.event_type = 'REPORT_GENERATED' AND h.report_path IS NOT NULL
            ORDER BY h.created_at DESC
            LIMIT 30
            """,
            (current_user.id,),
            fetch="all",
        )

    if request.method == "POST":
        mri_id = request.form.get("mri_id", type=int)
        if not mri_id:
            flash(t("rep.err_select_mri"), "danger")
            return redirect(url_for("reports.index"))

        mri = get_authorized_mri(mri_id)
        patient = execute_query(
            "SELECT * FROM patients WHERE id = %s",
            (mri["patient_db_id"],),
            fetch="one",
        )
        prediction = execute_query(
            "SELECT * FROM predictions WHERE mri_image_id = %s ORDER BY id DESC LIMIT 1",
            (mri_id,),
            fetch="one",
        )
        segmentation = execute_query(
            "SELECT * FROM segmentation_results WHERE mri_image_id = %s ORDER BY id DESC LIMIT 1",
            (mri_id,),
            fetch="one",
        )

        active_lang = current_lang()
        pdf_name = f"report_{patient['patient_id']}_mri{mri_id}_{active_lang}_{uuid.uuid4().hex[:8]}.pdf"
        pdf_abs = current_app.config["REPORTS_FOLDER"] / pdf_name
        generate_patient_pdf_report(
            output_pdf_path=pdf_abs,
            base_dir=current_app.config["BASE_DIR"],
            patient=patient,
            mri=mri,
            prediction=prediction,
            segmentation=segmentation,
            disclaimer_text=t("app.disclaimer", lang=active_lang),
            lang=active_lang,
        )

        pdf_rel = str(pdf_abs.relative_to(current_app.config["BASE_DIR"])).replace("\\", "/")
        hist_id = execute_query(
            """
            INSERT INTO patient_history (
                patient_db_id, mri_image_id, prediction_id, segmentation_id,
                created_by, event_type, summary, details_json, report_path
            )
            VALUES (%s, %s, %s, %s, %s, 'REPORT_GENERATED', %s, %s, %s)
            """,
            (
                patient["id"],
                mri_id,
                prediction["id"] if prediction else None,
                segmentation["id"] if segmentation else None,
                current_user.id,
                f"Generated PDF report ({active_lang}) for {patient['patient_id']} (MRI #{mri_id})",
                json.dumps({"filename": pdf_name, "lang": active_lang}),
                pdf_rel,
            ),
            fetch="lastrowid",
            commit=True,
        )
        flash(t("rep.flash_done"), "success")
        return redirect(url_for("reports.download_report", history_id=hist_id))

    return render_template(
        "report.html",
        mris=mris,
        generated_reports=generated_reports,
        disclaimer=t("app.disclaimer"),
    )


@reports_bp.route("/download/<int:history_id>")
@login_required
def download_report(history_id: int):
    row = execute_query(
        """
        SELECT h.*, p.user_id AS owner_id
        FROM patient_history h
        JOIN patients p ON p.id = h.patient_db_id
        WHERE h.id = %s AND h.report_path IS NOT NULL
        """,
        (history_id,),
        fetch="one",
    )
    if not row:
        abort(404)
    if current_user.role != "admin" and int(row["owner_id"]) != int(current_user.id):
        abort(403)

    pdf_path: Path = (current_app.config["BASE_DIR"] / row["report_path"]).resolve()
    if not pdf_path.exists():
        abort(404)
    return send_file(pdf_path, as_attachment=True, download_name=pdf_path.name)
