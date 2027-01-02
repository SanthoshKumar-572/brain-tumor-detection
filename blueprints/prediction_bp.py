"""
Classification blueprint: single-model (CNN, ResNet50, EfficientNetB0, ViT)
and weighted soft-voting ensemble predictions with Grad-CAM / Attention Rollout.
"""

import json

from flask import Blueprint, current_app, flash, render_template, request
from flask_login import current_user, login_required

from database import execute_query
from models.model_registry import CLASSIFIER_KEYS, model_registry
from preprocessing.image_preprocessing import preprocess_mri_image, translate_quality_notes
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


def _auto_preprocess(mri_row):
    """One-button flow: preprocess automatically before classifying.

    No-op if a preprocessed image already exists. On failure, keep the raw
    image (classification still works) and warn instead of blocking.
    Returns the (possibly refreshed) MRI row.
    """
    base_dir = current_app.config["BASE_DIR"]
    existing = mri_row.get("preprocessed_path")
    if existing and (base_dir / existing).exists():
        return mri_row
    try:
        out_name = f"prep_{mri_row['id']}_{mri_row['stored_filename']}.png"
        dst_abs = current_app.config["PREPROCESSED_FOLDER"] / out_name
        stats = preprocess_mri_image(
            src_path=base_dir / mri_row["file_path"],
            dst_path=dst_abs,
            target_size=current_app.config["IMAGE_TARGET_SIZE"],
            apply_denoise=True,
            apply_clahe=True,
            brightness_delta=0,
        )
        rel_prep = str(dst_abs.relative_to(base_dir)).replace("\\", "/")
        execute_query(
            "UPDATE mri_images SET preprocessed_path = %s WHERE id = %s",
            (rel_prep, mri_row["id"]),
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
                mri_row["patient_db_id"],
                mri_row["id"],
                current_user.id,
                "Auto-preprocessed MRI before Check Scan (Denoise=True, CLAHE=True)",
                json.dumps(stats),
            ),
            fetch="none",
            commit=True,
        )
        return get_authorized_mri(mri_row["id"]) or mri_row
    except Exception as exc:  # never block the result on preprocessing
        current_app.logger.exception("Auto-preprocess failed: %s", exc)
        flash("Image cleaning failed, checking the original scan instead.", "warning")
        return mri_row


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
    needs_confirm = False
    quality_status = (selected_mri or {}).get("quality_status") or "PASS"
    poor_quality = quality_status in ("WARN", "FAIL")

    if request.method == "POST":
        if not selected_mri:
            flash(t("pred.err_no_mri"), "danger")
        elif poor_quality and request.form.get("confirm_poor") != "1":
            # Poor scan: stop and ask before giving a possibly-wrong result.
            needs_confirm = True
            flash(
                "Image quality is poor, so the result may be wrong. "
                "Please upload a clearer scan, or confirm to continue anyway.",
                "warning",
            )
        else:
            model_choice = request.form.get("model_name", "ensemble").strip().lower()
            selected_mri = _auto_preprocess(selected_mri)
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
        needs_confirm=needs_confirm,
        poor_quality=poor_quality,
        quality_notes=translate_quality_notes((selected_mri or {}).get("quality_notes")),
        disclaimer=t("app.disclaimer"),
    )
