"""
MRI image quality verification and preprocessing utilities:
resize, edge-preserving denoising, CLAHE contrast enhancement, brightness adjustment,
and [0, 1] float32 normalization for inference.
"""

from pathlib import Path
import re
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

from utils.i18n import t


def compute_image_quality(image_path: Path) -> dict[str, Any]:
    """
    Assess MRI image quality using resolution, Laplacian variance (blur),
    and mean grayscale intensity (brightness).
    """
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return {
            "width": 0,
            "height": 0,
            "blur_score": 0.0,
            "brightness_score": 0.0,
            "quality_status": "FAIL",
            "quality_notes": "Could not decode image via OpenCV.",
        }

    height, width = img.shape[:2]
    blur_score = float(cv2.Laplacian(img, cv2.CV_64F).var())
    brightness_score = float(np.mean(img))

    notes: list[str] = []
    status = "PASS"

    if width < 128 or height < 128:
        status = "WARN"
        notes.append(f"Low resolution ({width}x{height}; recommended >=128x128)")

    if blur_score < 35.0:
        status = "WARN"
        notes.append(f"Possible blur detected (Laplacian variance={blur_score:.1f} < 35)")

    if brightness_score < 18.0:
        status = "WARN"
        notes.append(f"Very dark image (mean brightness={brightness_score:.1f} < 18)")
    elif brightness_score > 235.0:
        status = "WARN"
        notes.append(
            f"Overexposed image (mean brightness={brightness_score:.1f} > 235)"
        )

    if not notes:
        notes.append("Resolution, sharpness, and brightness within acceptable range.")

    return {
        "width": int(width),
        "height": int(height),
        "blur_score": round(blur_score, 3),
        "brightness_score": round(brightness_score, 3),
        "quality_status": status,
        "quality_notes": "; ".join(notes),
    }


def translate_quality_notes(raw_notes: str | None, lang: str | None = None) -> str:
    """Translate persisted MRI quality notes dynamically into the active language."""
    if not raw_notes:
        return t("quality.note_ok", lang=lang)

    parts = [p.strip() for p in raw_notes.split(";") if p.strip()]
    translated: list[str] = []
    for p in parts:
        if p.startswith("Resolution, sharpness, and brightness"):
            translated.append(t("quality.note_ok", lang=lang))
        elif p.startswith("Could not decode"):
            translated.append(t("quality.note_decode_fail", lang=lang))
        elif p.startswith("Low resolution"):
            m = re.search(r"\((\d+)x(\d+)", p)
            if m:
                translated.append(t("quality.note_low_res", lang=lang, w=m.group(1), h=m.group(2)))
            else:
                translated.append(p)
        elif p.startswith("Possible blur detected"):
            m = re.search(r"variance=([0-9.]+)", p)
            translated.append(t("quality.note_blur", lang=lang, score=m.group(1) if m else "?"))
        elif p.startswith("Very dark image"):
            m = re.search(r"brightness=([0-9.]+)", p)
            translated.append(t("quality.note_dark", lang=lang, score=m.group(1) if m else "?"))
        elif p.startswith("Overexposed image"):
            m = re.search(r"brightness=([0-9.]+)", p)
            translated.append(t("quality.note_bright", lang=lang, score=m.group(1) if m else "?"))
        else:
            translated.append(p)
    return "; ".join(translated)


def preprocess_mri_image(
    src_path: Path,
    dst_path: Path,
    target_size: tuple[int, int] = (224, 224),
    apply_denoise: bool = True,
    apply_clahe: bool = True,
    brightness_delta: int = 0,
) -> dict[str, Any]:
    """
    Apply deterministic MRI preprocessing:
      1. Read with EXIF orientation fix -> RGB
      2. Resize to target_size (width, height)
      3. Edge-preserving bilateral denoising (optional)
      4. CLAHE contrast enhancement on LAB L-channel (optional)
      5. Brightness adjustment (optional)
    Saves processed image as PNG to dst_path and returns summary metadata.
    """
    with Image.open(src_path) as pil_img:
        pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
        orig_w, orig_h = pil_img.size
        rgb = np.array(pil_img, dtype=np.uint8)

    resized = cv2.resize(rgb, target_size, interpolation=cv2.INTER_AREA)
    processed = resized

    if apply_denoise:
        processed = cv2.bilateralFilter(processed, d=5, sigmaColor=35, sigmaSpace=35)

    if apply_clahe:
        lab = cv2.cvtColor(processed, cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_eq = clahe.apply(l_ch)
        lab_eq = cv2.merge((l_eq, a_ch, b_ch))
        processed = cv2.cvtColor(lab_eq, cv2.COLOR_LAB2RGB)

    if brightness_delta != 0:
        processed = cv2.convertScaleAbs(processed, alpha=1.0, beta=int(brightness_delta))

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(processed).save(dst_path, format="PNG")

    return {
        "original_size": f"{orig_w}x{orig_h}",
        "processed_size": f"{target_size[0]}x{target_size[1]}",
        "apply_denoise": apply_denoise,
        "apply_clahe": apply_clahe,
        "brightness_delta": int(brightness_delta),
        "mean_intensity": round(float(np.mean(processed)), 3),
        "std_intensity": round(float(np.std(processed)), 3),
    }


def load_model_input(
    image_path: Path, target_size: tuple[int, int] = (224, 224)
) -> np.ndarray:
    """
    Load an MRI image as a normalized float32 tensor in [0.0, 1.0]
    with shape (1, height, width, 3). Used identically across training eval & inference.
    """
    with Image.open(image_path) as pil_img:
        pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
        pil_img = pil_img.resize(target_size, Image.Resampling.BILINEAR)
        arr = np.asarray(pil_img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)
