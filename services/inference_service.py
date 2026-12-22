"""
Inference & explainability service layer for Classification (single + ensemble),
Grad-CAM / Attention Rollout, and U-Net Segmentation with DB persistence.
"""

import json
from pathlib import Path
import time
from typing import Any, Optional
import uuid

import cv2
import numpy as np
from PIL import Image, ImageOps

from database import execute_query
from explainability.gradcam import save_explainability_overlay
from models.ensemble import weighted_soft_vote
from models.model_registry import CLASSIFIER_KEYS, model_registry
from preprocessing.image_preprocessing import load_model_input
from utils.i18n import normalize_class_code

NO_MASK_MESSAGE = "No valid segmentation mask could be generated."


def _resolve_mri_image_path(mri_row: dict[str, Any], base_dir: Path) -> Path:
    """Prefer preprocessed MRI if available; otherwise use raw uploaded MRI."""
    if mri_row.get("preprocessed_path"):
        cand = base_dir / mri_row["preprocessed_path"]
        if cand.exists():
            return cand
    return base_dir / mri_row["file_path"]


def run_classification(
    mri_row: dict[str, Any],
    model_key: str,
    requested_by: int,
    base_dir: Path,
    saved_models_dir: Path,
    gradcam_dir: Path,
) -> dict[str, Any]:
    """
    Execute single-model or weighted soft-voting ensemble classification,
    generate Grad-CAM / Attention Rollout overlay, and persist to DB.
    """
    class_info = model_registry.get_class_indices(saved_models_dir)
    idx_to_class: dict[str, str] = class_info["idx_to_class"]
    num_classes = len(idx_to_class)

    img_path = _resolve_mri_image_path(mri_row, base_dir)
    t0 = time.perf_counter()

    individual_details: dict[str, Any] = {}
    if model_key == "ensemble":
        weights = model_registry.get_ensemble_weights(saved_models_dir)
        model_probs: dict[str, np.ndarray] = {}
        active_keys = [
            k for k in CLASSIFIER_KEYS if k in model_registry.available_models(saved_models_dir)
        ]
        if not active_keys:
            raise FileNotFoundError("No trained classification models found in saved_models/.")

        for k in active_keys:
            m = model_registry.get_model(k, saved_models_dir)
            in_size = model_registry.get_input_size(k, saved_models_dir)
            tensor = load_model_input(img_path, target_size=in_size)
            probs = m.predict(tensor, verbose=0)[0]
            model_probs[k] = probs
            pred_i = int(np.argmax(probs))
            individual_details[k] = {
                "predicted_class": normalize_class_code(idx_to_class[str(pred_i)]),
                "confidence": round(float(probs[pred_i]), 4),
                "weight": round(float(weights.get(k, 0.0)), 4),
                "probabilities": {
                    normalize_class_code(idx_to_class[str(i)]): round(float(probs[i]), 4)
                    for i in range(num_classes)
                },
            }

        final_probs = weighted_soft_vote(model_probs, weights)
        # Explain ensemble using highest-weighted convolutional model (or fallback to first conv)
        conv_candidates = [k for k in active_keys if k != "vit"]
        explain_key = (
            max(conv_candidates, key=lambda k: weights.get(k, 0.0))
            if conv_candidates
            else active_keys[0]
        )
        explain_model = model_registry.get_model(explain_key, saved_models_dir)
        explain_tensor = load_model_input(
            img_path, target_size=model_registry.get_input_size(explain_key, saved_models_dir)
        )
    else:
        if model_key not in CLASSIFIER_KEYS:
            raise ValueError(f"Unknown model key '{model_key}'.")
        model = model_registry.get_model(model_key, saved_models_dir)
        in_size = model_registry.get_input_size(model_key, saved_models_dir)
        tensor = load_model_input(img_path, target_size=in_size)
        final_probs = model.predict(tensor, verbose=0)[0]
        explain_key = model_key
        explain_model = model
        explain_tensor = tensor

    pred_idx = int(np.argmax(final_probs))
    predicted_class = normalize_class_code(idx_to_class[str(pred_idx)])
    confidence = float(final_probs[pred_idx])
    prob_dict = {
        normalize_class_code(idx_to_class[str(i)]): round(float(final_probs[i]), 4)
        for i in range(num_classes)
    }

    grad_filename = f"gradcam_{mri_row['id']}_{model_key}_{uuid.uuid4().hex[:8]}.png"
    grad_abs_path = gradcam_dir / grad_filename
    explain_method, _ = save_explainability_overlay(
        model=explain_model,
        model_key=explain_key,
        image_path=img_path,
        img_tensor=explain_tensor,
        output_path=grad_abs_path,
        class_index=pred_idx,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    grad_rel = str(grad_abs_path.relative_to(base_dir)).replace("\\", "/")

    pred_id = execute_query(
        """
        INSERT INTO predictions (
            patient_db_id, mri_image_id, requested_by, model_name,
            predicted_class, confidence, probabilities_json,
            individual_models_json, gradcam_path, explainability_method,
            inference_time_ms
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """,
        (
            mri_row["patient_db_id"],
            mri_row["id"],
            requested_by,
            model_key,
            predicted_class,
            round(confidence, 4),
            json.dumps(prob_dict),
            json.dumps(individual_details) if individual_details else None,
            grad_rel,
            explain_method,
            elapsed_ms,
        ),
        fetch="lastrowid",
        commit=True,
    )

    execute_query(
        """
        INSERT INTO patient_history (
            patient_db_id, mri_image_id, prediction_id, created_by,
            event_type, summary, details_json
        )
        VALUES (%s, %s, %s, %s, 'CLASSIFICATION', %s, %s)
        """,
        (
            mri_row["patient_db_id"],
            mri_row["id"],
            pred_id,
            requested_by,
            f"{model_key.upper()} predicted {predicted_class} ({confidence * 100:.2f}% model confidence)",
            json.dumps({"model": model_key, "class": predicted_class, "confidence": round(confidence, 4)}),
        ),
        fetch="none",
        commit=True,
    )

    return execute_query("SELECT * FROM predictions WHERE id = %s", (pred_id,), fetch="one")


def run_segmentation(
    mri_row: dict[str, Any],
    latest_prediction: Optional[dict[str, Any]],
    requested_by: int,
    base_dir: Path,
    saved_models_dir: Path,
    seg_dir: Path,
) -> dict[str, Any]:
    """
    Run U-Net tumor segmentation.
    Skips U-Net if latest classification predicted 'No Tumor' or if mask quality fails,
    recording the exact message: "No valid segmentation mask could be generated."
    """
    prediction_id = latest_prediction["id"] if latest_prediction else None

    if latest_prediction and normalize_class_code(latest_prediction["predicted_class"]) == "notumor":
        seg_id = execute_query(
            """
            INSERT INTO segmentation_results (
                patient_db_id, mri_image_id, prediction_id, requested_by,
                has_valid_mask, status_message, tumor_area_pixels, total_area_pixels,
                tumor_area_percent, inference_time_ms
            )
            VALUES (%s, %s, %s, %s, 0, %s, 0, 0, 0.000, 0.0)
            """,
            (
                mri_row["patient_db_id"],
                mri_row["id"],
                prediction_id,
                requested_by,
                NO_MASK_MESSAGE,
            ),
            fetch="lastrowid",
            commit=True,
        )
        return execute_query("SELECT * FROM segmentation_results WHERE id = %s", (seg_id,), fetch="one")

    unet = model_registry.get_model("unet", saved_models_dir)
    in_size = model_registry.get_input_size("unet", saved_models_dir)  # (W, H)
    img_path = _resolve_mri_image_path(mri_row, base_dir)

    t0 = time.perf_counter()
    with Image.open(img_path) as pil_img:
        pil_img = ImageOps.exif_transpose(pil_img)
        orig_rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
        gray = np.asarray(pil_img.convert("L").resize(in_size, Image.Resampling.BILINEAR), dtype=np.float32) / 255.0

    inp = np.expand_dims(gray, axis=(0, -1))
    prob_map = unet.predict(inp, verbose=0)[0, :, :, 0]
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    orig_h, orig_w = orig_rgb.shape[:2]
    prob_full = cv2.resize(prob_map, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    binary_mask = (prob_full >= 0.5).astype(np.uint8)

    tumor_pixels = int(np.count_nonzero(binary_mask))
    total_pixels = int(orig_h * orig_w)
    area_pct = (tumor_pixels / float(total_pixels)) * 100.0 if total_pixels > 0 else 0.0
    mean_conf = float(prob_full[binary_mask == 1].mean()) if tumor_pixels > 0 else 0.0

    # Reject empty or implausible full-slice masks
    is_valid = tumor_pixels >= 25 and area_pct <= 70.0 and mean_conf >= 0.52

    if not is_valid:
        seg_id = execute_query(
            """
            INSERT INTO segmentation_results (
                patient_db_id, mri_image_id, prediction_id, requested_by,
                has_valid_mask, status_message, tumor_area_pixels, total_area_pixels,
                tumor_area_percent, mean_mask_confidence, inference_time_ms
            )
            VALUES (%s, %s, %s, %s, 0, %s, 0, %s, 0.000, %s, %s)
            """,
            (
                mri_row["patient_db_id"],
                mri_row["id"],
                prediction_id,
                requested_by,
                NO_MASK_MESSAGE,
                total_pixels,
                round(mean_conf, 4),
                elapsed_ms,
            ),
            fetch="lastrowid",
            commit=True,
        )
        return execute_query("SELECT * FROM segmentation_results WHERE id = %s", (seg_id,), fetch="one")

    seg_dir.mkdir(parents=True, exist_ok=True)
    uid = uuid.uuid4().hex[:8]
    mask_path = seg_dir / f"mask_{mri_row['id']}_{uid}.png"
    overlay_path = seg_dir / f"overlay_{mri_row['id']}_{uid}.png"

    Image.fromarray(binary_mask * 255).save(mask_path, format="PNG")

    overlay = orig_rgb.copy()
    red_tint = np.zeros_like(orig_rgb)
    red_tint[:, :, 0] = 255
    mask_bool = binary_mask == 1
    overlay[mask_bool] = cv2.addWeighted(orig_rgb, 0.55, red_tint, 0.45, 0)[mask_bool]
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (0, 255, 180), 2)
    Image.fromarray(overlay).save(overlay_path, format="PNG")

    mask_rel = str(mask_path.relative_to(base_dir)).replace("\\", "/")
    overlay_rel = str(overlay_path.relative_to(base_dir)).replace("\\", "/")
    status_msg = f"Segmentation mask generated ({tumor_pixels} px, {area_pct:.2f}% of slice)."

    seg_id = execute_query(
        """
        INSERT INTO segmentation_results (
            patient_db_id, mri_image_id, prediction_id, requested_by,
            has_valid_mask, status_message, mask_path, overlay_path,
            tumor_area_pixels, total_area_pixels, tumor_area_percent,
            mean_mask_confidence, inference_time_ms
        )
        VALUES (%s, %s, %s, %s, 1, %s, %s, %s, %s, %s, %s, %s, %s)
        """,
        (
            mri_row["patient_db_id"],
            mri_row["id"],
            prediction_id,
            requested_by,
            status_msg,
            mask_rel,
            overlay_rel,
            tumor_pixels,
            total_pixels,
            round(area_pct, 3),
            round(mean_conf, 4),
            elapsed_ms,
        ),
        fetch="lastrowid",
        commit=True,
    )

    execute_query(
        """
        INSERT INTO patient_history (
            patient_db_id, mri_image_id, prediction_id, segmentation_id, created_by,
            event_type, summary, details_json
        )
        VALUES (%s, %s, %s, %s, %s, 'SEGMENTATION', %s, %s)
        """,
        (
            mri_row["patient_db_id"],
            mri_row["id"],
            prediction_id,
            seg_id,
            requested_by,
            status_msg,
            json.dumps({"tumor_area_pixels": tumor_pixels, "tumor_area_percent": round(area_pct, 3)}),
        ),
        fetch="none",
        commit=True,
    )

    return execute_query("SELECT * FROM segmentation_results WHERE id = %s", (seg_id,), fetch="one")
