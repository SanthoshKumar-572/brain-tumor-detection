"""
Classification blueprint: single-model (CNN, ResNet50, EfficientNetB0, ViT)
and weighted soft-voting ensemble predictions with Grad-CAM / Attention Rollout.
"""

import json

from flask import Blueprint, current_app, flash, render_template, request
from flask_login import current_user, login_required

from database import execute_query
from models.model_registry import CLASSIFIER_KEYS, model_registry
from services.inference_service import run_classification
from utils.i18n import class_label, normalize_class_code, t
from utils.security import get_authorized_mri

prediction_bp = Blueprint("prediction", __name__, url_prefix="/prediction")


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


@prediction_bp.route("/", methods=["GET", "POST"])
@login_required
def index():
    mris = _get_accessible_mris()
    saved_dir = current_app.config["SAVED_MODELS_FOLDER"]
    available_classifiers = [
        k for k in CLASSIFIER_KEYS if k in model_registry.available_models(saved_dir)
    ]

    selected_mri_id = request.values.get("mri_id", type=int) or (mris[0]["id"] if mris else None)
    selected_mri = get_authorized_mri(selected_mri_id) if selected_mri_id else None
    prediction_row = None

    if request.method == "POST":
        if not selected_mri:
            flash(t("pred.err_no_mri"), "danger")
        else:
            model_choice = request.form.get("model_name", "ensemble").strip().lower()
            try:
                prediction_row = run_classification(
                    mri_row=selected_mri,
                    model_key=model_choice,
                    requested_by=current_user.id,
                    base_dir=current_app.config["BASE_DIR"],
                    saved_models_dir=saved_dir,
                    gradcam_dir=current_app.config["GRADCAM_FOLDER"],
                )
                flash(
                    t(
                        "pred.flash_done",
                        model=model_choice.upper(),
                        cls=class_label(prediction_row["predicted_class"]),
                        conf=f"{float(prediction_row['confidence']) * 100:.2f}",
                    ),
                    "success",
                )
            except Exception as exc:
                current_app.logger.exception("Classification failed: %s", exc)
                flash(t("pred.err_failed", err=str(exc)), "danger")

    if prediction_row is None and selected_mri is not None:
        prediction_row = execute_query(
            "SELECT * FROM predictions WHERE mri_image_id = %s ORDER BY id DESC LIMIT 1",
            (selected_mri["id"],),
            fetch="one",
        )

    probs_dict: dict[str, float] = {}
    probs_chart_labels: list[str] = []
    probs_chart_values: list[float] = []
    individual_dict: dict = {}

    if prediction_row:
        raw_p = prediction_row["probabilities_json"]
        parsed_p = json.loads(raw_p) if isinstance(raw_p, str) else (raw_p or {})
        for k, v in parsed_p.items():
            code = normalize_class_code(k)
            probs_dict[code] = float(v)
            probs_chart_labels.append(class_label(code))
            probs_chart_values.append(round(float(v) * 100.0, 2))

        raw_ind = prediction_row.get("individual_models_json")
        if raw_ind:
            parsed_ind = json.loads(raw_ind) if isinstance(raw_ind, str) else raw_ind
            for mk, mv in parsed_ind.items():
                item = dict(mv)
                item["class_code"] = normalize_class_code(item.get("predicted_class"))
                individual_dict[mk] = item

    return render_template(
        "prediction.html",
        mris=mris,
        selected_mri=selected_mri,
        available_classifiers=available_classifiers,
        prediction=prediction_row,
        probs_dict=probs_dict,
        probs_chart_labels=probs_chart_labels,
        probs_chart_values=probs_chart_values,
        individual_dict=individual_dict,
        disclaimer=t("app.disclaimer"),
    )
