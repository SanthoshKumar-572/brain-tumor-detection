"""
Training-only data augmentation utilities.
IMPORTANT: Augmentation is applied exclusively during model training, never on validation,
test, or inference images (validation/test receive resize + normalization only).
"""

import base64
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf


def build_keras_augmentation_layer(seed: int = 42) -> tf.keras.Sequential:
    """
    Create a Keras preprocessing augmentation pipeline for training batches only.
    Expects float32 inputs in [0.0, 1.0].
    """
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal", seed=seed),
            tf.keras.layers.RandomRotation(0.06, fill_mode="constant", seed=seed),
            tf.keras.layers.RandomZoom(0.08, fill_mode="constant", seed=seed),
            tf.keras.layers.RandomTranslation(
                height_factor=0.06, width_factor=0.06, fill_mode="constant", seed=seed
            ),
            tf.keras.layers.RandomBrightness(factor=0.12, value_range=(0.0, 1.0), seed=seed),
        ],
        name="training_only_augmentation",
    )


def apply_single_numpy_augmentation(
    img_rgb: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, str]:
    """
    Apply deterministic-style stochastic OpenCV/NumPy augmentations (rotation, flip,
    zoom, shift, brightness) to a uint8 RGB image for training visualization preview.
    """
    h, w = img_rgb.shape[:2]
    ops: list[str] = []
    out = img_rgb.copy()

    if rng.random() < 0.5:
        out = cv2.flip(out, 1)
        ops.append("Horizontal Flip")

    angle = float(rng.uniform(-15.0, 15.0))
    scale = float(rng.uniform(0.92, 1.08))
    tx = float(rng.uniform(-0.06, 0.06) * w)
    ty = float(rng.uniform(-0.06, 0.06) * h)

    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    mat[0, 2] += tx
    mat[1, 2] += ty
    out = cv2.warpAffine(
        out, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)
    )
    ops.append(f"Rot {angle:+.1f}° / Zoom {scale:.2f}x")

    beta = int(rng.integers(-22, 23))
    out = cv2.convertScaleAbs(out, alpha=1.0, beta=beta)
    ops.append(f"Brightness {beta:+d}")

    return out, ", ".join(ops)


def generate_augmentation_preview(
    image_path: Path, count: int = 6, target_size: tuple[int, int] = (224, 224)
) -> list[dict[str, str]]:
    """
    Generate base64-encoded PNG previews showing how the training augmentation pipeline
    transforms an MRI image (for educational inspection only).
    """
    with Image.open(image_path) as pil_img:
        pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
        pil_img = pil_img.resize(target_size, Image.Resampling.BILINEAR)
        base_arr = np.asarray(pil_img, dtype=np.uint8)

    rng = np.random.default_rng(42)
    previews: list[dict[str, str]] = []
    for idx in range(count):
        aug_arr, desc = apply_single_numpy_augmentation(base_arr, rng)
        buf = BytesIO()
        Image.fromarray(aug_arr).save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        previews.append(
            {
                "index": str(idx + 1),
                "description": desc,
                "data_uri": f"data:image/png;base64,{b64}",
            }
        )
    return previews
