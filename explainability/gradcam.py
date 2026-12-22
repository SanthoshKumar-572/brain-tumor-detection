"""
Explainability module:
  - Grad-CAM for convolutional architectures (CNN, ResNet50, EfficientNetB0)
  - Attention Rollout for Vision Transformer (ViT)
"""

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf


def _find_target_conv_layer(model: tf.keras.Model, model_key: str) -> str:
    """Resolve the last spatial convolutional/activation layer name for Grad-CAM."""
    preferred = {
        "cnn": "last_conv_relu",
        "resnet50": "conv5_block3_out",
        "efficientnetb0": "top_activation",
    }
    pref = preferred.get(model_key)
    if pref:
        try:
            model.get_layer(pref)
            return pref
        except ValueError:
            pass

    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
        if hasattr(layer, "output_shape") and isinstance(layer.output_shape, tuple):
            if len(layer.output_shape) == 4 and "input" not in layer.name:
                return layer.name
    raise ValueError(f"No 4D convolutional layer found in model '{model.name}' for Grad-CAM.")


def compute_gradcam_heatmap(
    model: tf.keras.Model,
    img_tensor: np.ndarray,
    model_key: str,
    class_index: Optional[int] = None,
) -> np.ndarray:
    """
    Compute a normalized [0, 1] 2D Grad-CAM heatmap for a single input tensor (1, H, W, 3).
    """
    layer_name = _find_target_conv_layer(model, model_key)
    grad_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(layer_name).output, model.output],
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(tf.cast(img_tensor, tf.float32), training=False)
        if class_index is None:
            class_index = int(tf.argmax(predictions[0]))
        class_channel = predictions[:, class_index]

    grads = tape.gradient(class_channel, conv_outputs)
    if grads is None:
        return np.zeros(img_tensor.shape[1:3], dtype=np.float32)

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_map = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_map * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0.0)
    max_val = tf.reduce_max(heatmap)
    if float(max_val) > 1e-8:
        heatmap = heatmap / max_val
    return heatmap.numpy().astype(np.float32)


def compute_vit_attention_rollout(
    model: tf.keras.Model,
    img_tensor: np.ndarray,
) -> np.ndarray:
    """
    Compute Attention Rollout across all MultiHeadAttention blocks of the ViT model.
    Returns a normalized [0, 1] 2D spatial relevance map matching the input HxW.
    """
    x = model.get_layer("patch_extract")(tf.cast(img_tensor, tf.float32))
    x = model.get_layer("patch_encoder")(x)

    attention_matrices: list[np.ndarray] = []
    idx = 0
    while True:
        try:
            ln1 = model.get_layer(f"vit_ln1_{idx}")
            mha = model.get_layer(f"vit_mha_{idx}")
            skip1 = model.get_layer(f"vit_skip1_{idx}")
            ln2 = model.get_layer(f"vit_ln2_{idx}")
            mlp1 = model.get_layer(f"vit_mlp1_{idx}")
            mlp2 = model.get_layer(f"vit_mlp2_{idx}")
            skip2 = model.get_layer(f"vit_skip2_{idx}")
        except ValueError:
            break

        x_norm = ln1(x, training=False)
        attn_out, attn_scores = mha(
            x_norm, x_norm, return_attention_scores=True, training=False
        )
        # attn_scores shape: (1, num_heads, N, N)
        attention_matrices.append(attn_scores[0].numpy())

        x2 = skip1([attn_out, x])
        x3 = ln2(x2, training=False)
        x3 = mlp1(x3)
        x3 = mlp2(x3)
        x = skip2([x3, x2])
        idx += 1

    if not attention_matrices:
        return np.zeros(img_tensor.shape[1:3], dtype=np.float32)

    num_tokens = attention_matrices[0].shape[-1]
    rollout = np.eye(num_tokens, dtype=np.float32)

    for attn in attention_matrices:
        # Mean across heads -> (N, N)
        attn_heads_fused = np.mean(attn, axis=0)
        # Account for residual skip connection
        aug_attn = 0.5 * attn_heads_fused + 0.5 * np.eye(num_tokens, dtype=np.float32)
        aug_attn = aug_attn / (aug_attn.sum(axis=-1, keepdims=True) + 1e-8)
        rollout = aug_attn @ rollout

    # ViT uses GlobalAveragePooling1D over all patch tokens -> column mean gives token salience
    token_salience = rollout.mean(axis=0)
    grid_side = int(np.sqrt(num_tokens))
    if grid_side * grid_side != num_tokens:
        return np.zeros(img_tensor.shape[1:3], dtype=np.float32)

    grid = token_salience.reshape(grid_side, grid_side)
    grid = grid - grid.min()
    if grid.max() > 1e-8:
        grid = grid / grid.max()
    return grid.astype(np.float32)


def save_explainability_overlay(
    model: tf.keras.Model,
    model_key: str,
    image_path: Path,
    img_tensor: np.ndarray,
    output_path: Path,
    class_index: Optional[int] = None,
) -> tuple[str, Path]:
    """
    Generate and save a Grad-CAM (CNN/ResNet50/EfficientNetB0) or Attention Rollout (ViT)
    overlay PNG alongside the original MRI. Returns (method_name, output_path).
    """
    if model_key == "vit":
        heatmap = compute_vit_attention_rollout(model, img_tensor)
        method = "Attention Rollout"
    else:
        heatmap = compute_gradcam_heatmap(model, img_tensor, model_key, class_index=class_index)
        method = "Grad-CAM"

    with Image.open(image_path) as pil_img:
        pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
        orig_rgb = np.asarray(pil_img, dtype=np.uint8)

    h, w = orig_rgb.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_CUBIC)
    heatmap_uint8 = np.uint8(np.clip(heatmap_resized * 255.0, 0, 255))
    heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    overlay = cv2.addWeighted(orig_rgb, 0.58, heatmap_rgb, 0.42, 0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(overlay).save(output_path, format="PNG")
    return method, output_path
