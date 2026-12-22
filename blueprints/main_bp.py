"""
Main application blueprint: root redirect, language switching, dashboard,
model performance page, and authenticated secure media serving.
"""

import json
from pathlib import Path
from urllib.parse import urlparse

from flask import (
    Blueprint,
    abort,
    current_app,
    flash,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)
from flask_login import current_user, login_required

from database import execute_query
from models.model_registry import model_registry
from utils.i18n import SUPPORTED, class_label, current_lang, t
from utils.security import get_authorized_mri

main_bp = Blueprint("main", __name__)


def _is_safe_same_site_url(target: str | None) -> str | None:
    """Return a sanitized relative path only if it belongs to the same host."""
    if not target:
        return None
    raw = target.strip()
    parsed = urlparse(raw)
    if parsed.scheme or parsed.netloc:
        if parsed.netloc != request.host:
            return None
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        return path if path.startswith("/") and not path.startswith("//") else None

    if raw.startswith("/") and not raw.startswith("//") and "\\" not in raw:
        return raw
    return None


@main_bp.route("/set-language/<string:code>")
def set_language(code: str):
    if code not in SUPPORTED:
        flash(t("flash.lang_invalid"), "danger")
        abort(400)

    session["lang"] = code
    if current_user.is_authenticated:
        execute_query(
            "UPDATE users SET language = %s WHERE id = %s",
            (code, current_user.id),
            fetch="none",
            commit=True,
        )
        current_user.language = code

    flash(t("flash.lang_updated", lang=code, language=SUPPORTED[code]), "info")

    next_target = _is_safe_same_site_url(request.args.get("next"))
    if next_target:
        return redirect(next_target)

    ref_target = _is_safe_same_site_url(request.referrer)
    if ref_target:
        return redirect(ref_target)

    return redirect(
        url_for("main.dashboard") if current_user.is_authenticated else url_for("auth.login")
    )


@main_bp.route("/")
def index():
    if current_user.is_authenticated:
        return redirect(url_for("main.dashboard"))
    return redirect(url_for("auth.login"))


@main_bp.route("/dashboard")
@login_required
def dashboard():
    if current_user.role == "admin":
        stats = {
            "patients": execute_query("SELECT COUNT(*) AS c FROM patients", fetch="one")["c"],
            "mris": execute_query("SELECT COUNT(*) AS c FROM mri_images", fetch="one")["c"],
            "predictions": execute_query("SELECT COUNT(*) AS c FROM predictions", fetch="one")["c"],
            "segmentations": execute_query(
                "SELECT COUNT(*) AS c FROM segmentation_results", fetch="one"
            )["c"],
        }
        recent_preds = execute_query(
            """
            SELECT pr.*, p.patient_id AS patient_code, p.full_name AS patient_name
            FROM predictions pr
            JOIN patients p ON p.id = pr.patient_db_id
            ORDER BY pr.created_at DESC
            LIMIT 8
            """,
            fetch="all",
        )
    else:
        uid = current_user.id
        stats = {
            "patients": execute_query(
                "SELECT COUNT(*) AS c FROM patients WHERE user_id = %s", (uid,), fetch="one"
            )["c"],
            "mris": execute_query(
                """
                SELECT COUNT(*) AS c FROM mri_images m
                JOIN patients p ON p.id = m.patient_db_id
                WHERE p.user_id = %s
                """,
                (uid,),
                fetch="one",
            )["c"],
            "predictions": execute_query(
                """
                SELECT COUNT(*) AS c FROM predictions pr
                JOIN patients p ON p.id = pr.patient_db_id
                WHERE p.user_id = %s
                """,
                (uid,),
                fetch="one",
            )["c"],
            "segmentations": execute_query(
                """
                SELECT COUNT(*) AS c FROM segmentation_results s
                JOIN patients p ON p.id = s.patient_db_id
                WHERE p.user_id = %s
                """,
                (uid,),
                fetch="one",
            )["c"],
        }
        recent_preds = execute_query(
            """
            SELECT pr.*, p.patient_id AS patient_code, p.full_name AS patient_name
            FROM predictions pr
            JOIN patients p ON p.id = pr.patient_db_id
            WHERE p.user_id = %s
            ORDER BY pr.created_at DESC
            LIMIT 8
            """,
            (uid,),
            fetch="all",
        )

    available_models = model_registry.available_models(
        current_app.config["SAVED_MODELS_FOLDER"]
    )
    return render_template(
        "dashboard.html",
        stats=stats,
        recent_preds=recent_preds,
        available_models=available_models,
        disclaimer=t("app.disclaimer"),
    )


@main_bp.route("/model-performance")
@login_required
def model_performance():
    """
    Display real evaluation metrics loaded from `model_performance` table
    (falling back to saved_models/*/metrics.json if DB sync hasn't run yet).
    """
    rows = execute_query(
        "SELECT * FROM model_performance ORDER BY model_type ASC, test_accuracy DESC, dice_coefficient DESC",
        fetch="all",
    )

    if not rows:
        saved_dir: Path = current_app.config["SAVED_MODELS_FOLDER"]
        rows = []
        for mf in sorted(saved_dir.glob("*/metrics.json")):
            data = json.loads(mf.read_text(encoding="utf-8"))
            rows.append(
                {
                    "model_name": data["model_name"],
                    "display_name": data.get("display_name", data["model_name"].upper()),
                    "model_type": data.get("model_type", "classification"),
                    "dataset_name": data.get("dataset_name", ""),
                    "image_size": data.get("image_size", ""),
                    "test_accuracy": data.get("test_accuracy"),
                    "macro_precision": data.get("macro_precision"),
                    "macro_recall": data.get("macro_recall"),
                    "macro_f1": data.get("macro_f1"),
                    "dice_coefficient": data.get("dice_coefficient"),
                    "iou_score": data.get("iou_score"),
                    "ensemble_weight": data.get("ensemble_weight"),
                    "per_class_metrics_json": data.get("per_class_metrics"),
                    "confusion_matrix_path": data.get("confusion_matrix_path"),
                    "training_curves_path": data.get("training_curves_path"),
                }
            )

    parsed_rows = []
    for r in rows:
        item = dict(r)
        pcm = item.get("per_class_metrics_json")
        if isinstance(pcm, str):
            item["per_class_metrics"] = json.loads(pcm)
        else:
            item["per_class_metrics"] = pcm or {}
        parsed_rows.append(item)

    cls_models = [r for r in parsed_rows if r["model_type"] in ("classification", "ensemble")]
    seg_models = [r for r in parsed_rows if r["model_type"] == "segmentation"]
    return render_template(
        "model_performance.html",
        cls_models=cls_models,
        seg_models=seg_models,
        disclaimer=t("app.disclaimer"),
        chart_title=t("perf.chart_card"),
        chart_acc_label=t("perf.chart_acc_label"),
        chart_f1_label=t("perf.chart_f1_label"),
    )


@main_bp.route("/media/mri/<int:mri_id>/<string:kind>")
@login_required
def serve_mri_asset(mri_id: int, kind: str):
    """Serve private MRI raw/preprocessed/gradcam/seg images strictly after ownership verification."""
    mri = get_authorized_mri(mri_id)
    base_dir: Path = current_app.config["BASE_DIR"]

    rel_path = None
    if kind == "raw":
        rel_path = mri.get("file_path")
    elif kind == "preprocessed":
        rel_path = mri.get("preprocessed_path")
    elif kind == "gradcam":
        pred = execute_query(
            "SELECT gradcam_path FROM predictions WHERE mri_image_id = %s ORDER BY id DESC LIMIT 1",
            (mri_id,),
            fetch="one",
        )
        rel_path = pred["gradcam_path"] if pred else None
    elif kind == "seg_mask":
        seg = execute_query(
            "SELECT mask_path FROM segmentation_results WHERE mri_image_id = %s ORDER BY id DESC LIMIT 1",
            (mri_id,),
            fetch="one",
        )
        rel_path = seg["mask_path"] if seg else None
    elif kind == "seg_overlay":
        seg = execute_query(
            "SELECT overlay_path FROM segmentation_results WHERE mri_image_id = %s ORDER BY id DESC LIMIT 1",
            (mri_id,),
            fetch="one",
        )
        rel_path = seg["overlay_path"] if seg else None
    else:
        abort(404)

    if not rel_path:
        abort(404)
    full_path = (base_dir / rel_path).resolve()
    if not full_path.exists():
        abort(404)
    return send_file(full_path)


@main_bp.route("/media/prediction/<int:pred_id>/gradcam")
@login_required
def serve_prediction_gradcam(pred_id: int):
    row = execute_query(
        """
        SELECT pr.gradcam_path, p.user_id
        FROM predictions pr
        JOIN patients p ON p.id = pr.patient_db_id
        WHERE pr.id = %s
        """,
        (pred_id,),
        fetch="one",
    )
    if not row:
        abort(404)
    if current_user.role != "admin" and int(row["user_id"]) != int(current_user.id):
        abort(403)
    if not row["gradcam_path"]:
        abort(404)
    full_path = (current_app.config["BASE_DIR"] / row["gradcam_path"]).resolve()
    if not full_path.exists():
        abort(404)
    return send_file(full_path)


@main_bp.route("/media/segmentation/<int:seg_id>/<string:kind>")
@login_required
def serve_segmentation_asset(seg_id: int, kind: str):
    row = execute_query(
        """
        SELECT s.mask_path, s.overlay_path, p.user_id
        FROM segmentation_results s
        JOIN patients p ON p.id = s.patient_db_id
        WHERE s.id = %s
        """,
        (seg_id,),
        fetch="one",
    )
    if not row:
        abort(404)
    if current_user.role != "admin" and int(row["user_id"]) != int(current_user.id):
        abort(403)
    rel = row["mask_path"] if kind == "mask" else row["overlay_path"] if kind == "overlay" else None
    if not rel:
        abort(404)
    full_path = (current_app.config["BASE_DIR"] / rel).resolve()
    if not full_path.exists():
        abort(404)
    return send_file(full_path)


@main_bp.route("/model-artifact/<string:model_name>/<string:filename>")
@login_required
def serve_model_artifact(model_name: str, filename: str):
    """Serve real confusion matrix / training curve PNGs from saved_models/<model_name>/."""
    allowed_models = {"cnn", "resnet50", "efficientnetb0", "vit", "ensemble", "unet"}
    allowed_files = {"confusion_matrix.png", "training_curves.png"}
    if model_name not in allowed_models or filename not in allowed_files:
        abort(404)
    target = (current_app.config["SAVED_MODELS_FOLDER"] / model_name / filename).resolve()
    if not target.exists():
        abort(404)
    return send_file(target)
