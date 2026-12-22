"""
Admin Dashboard blueprint: user management, system statistics, prediction audit,
and metrics synchronization from saved_models/. Protected strictly by role_required('admin').
"""

from flask import Blueprint, current_app, flash, redirect, render_template, url_for
from flask_login import current_user, login_required

from database import execute_query
from services.metrics_sync_service import sync_metrics_to_db
from utils.i18n import t
from utils.security import role_required

admin_bp = Blueprint("admin", __name__, url_prefix="/admin")


@admin_bp.route("/")
@login_required
@role_required("admin")
def dashboard():
    stats = {
        "users": execute_query("SELECT COUNT(*) AS c FROM users", fetch="one")["c"],
        "patients": execute_query("SELECT COUNT(*) AS c FROM patients", fetch="one")["c"],
        "mris": execute_query("SELECT COUNT(*) AS c FROM mri_images", fetch="one")["c"],
        "predictions": execute_query("SELECT COUNT(*) AS c FROM predictions", fetch="one")["c"],
        "segmentations": execute_query("SELECT COUNT(*) AS c FROM segmentation_results", fetch="one")["c"],
    }
    users = execute_query(
        "SELECT id, full_name, email, role, is_verified, is_active, last_login_at, created_at FROM users ORDER BY created_at DESC",
        fetch="all",
    )
    recent_predictions = execute_query(
        """
        SELECT pr.*, p.patient_id AS patient_code, u.email AS requested_by_email
        FROM predictions pr
        JOIN patients p ON p.id = pr.patient_db_id
        JOIN users u ON u.id = pr.requested_by
        ORDER BY pr.created_at DESC
        LIMIT 15
        """,
        fetch="all",
    )
    model_rows = execute_query(
        "SELECT * FROM model_performance ORDER BY model_type ASC, test_accuracy DESC",
        fetch="all",
    )
    return render_template(
        "admin.html",
        stats=stats,
        users=users,
        recent_predictions=recent_predictions,
        model_rows=model_rows,
    )


@admin_bp.route("/users/<int:user_id>/toggle-active", methods=["POST"])
@login_required
@role_required("admin")
def toggle_user_active(user_id: int):
    if user_id == current_user.id:
        flash(t("admin.flash_self_disable"), "warning")
        return redirect(url_for("admin.dashboard"))

    execute_query(
        "UPDATE users SET is_active = NOT is_active WHERE id = %s",
        (user_id,),
        fetch="none",
        commit=True,
    )
    flash(t("admin.flash_status_updated"), "success")
    return redirect(url_for("admin.dashboard"))


@admin_bp.route("/sync-metrics", methods=["POST"])
@login_required
@role_required("admin")
def sync_metrics():
    count = sync_metrics_to_db(
        current_app.config["SAVED_MODELS_FOLDER"],
        current_app.config["BASE_DIR"],
    )
    flash(t("admin.flash_synced", count=count), "success")
    return redirect(url_for("admin.dashboard"))
