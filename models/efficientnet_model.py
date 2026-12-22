"""
EfficientNetB0 transfer learning & two-stage fine-tuning model for Brain Tumor MRI classification.
Expects float32 inputs in [0.0, 1.0]; scales to [0.0, 255.0] internally for EfficientNet stem.
"""

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0


def build_efficientnet_model(
    input_shape: tuple[int, int, int] = (224, 224, 3),
    num_classes: int = 4,
    learning_rate: float = 1e-3,
    dropout_rate: float = 0.35,
) -> tuple[tf.keras.Model, list[str]]:
    """
    Build EfficientNetB0 with top-level graph layers so Grad-CAM can target `top_conv`.
    Returns (model, backbone_layer_names).
    """
    inputs = layers.Input(shape=input_shape, name="mri_input")
    scaled = layers.Rescaling(255.0, name="effnet_scale_255")(inputs)

    base = EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_tensor=scaled,
    )
    backbone_names = [layer.name for layer in base.layers if layer.name != "effnet_scale_255"]

    for layer in base.layers:
        if layer.name in backbone_names:
            layer.trainable = False

    x = layers.GlobalAveragePooling2D(name="gap")(base.output)
    x = layers.Dense(192, activation="relu", name="fc1")(x)
    x = layers.Dropout(dropout_rate, name="dropout_head")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="EfficientNetB0_Classifier")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, backbone_names


def unfreeze_efficientnet_top_layers(
    model: tf.keras.Model,
    backbone_names: list[str],
    unfreeze_from_prefix: str = "block6",
    learning_rate: float = 2e-5,
) -> tf.keras.Model:
    """Stage-2 fine-tuning: unfreeze top MBConv blocks while keeping BatchNorm frozen."""
    unfreeze = False
    name_set = set(backbone_names)
    for layer in model.layers:
        if layer.name not in name_set:
            continue
        if layer.name.startswith(unfreeze_from_prefix) or layer.name.startswith("top_"):
            unfreeze = True
        if unfreeze and not isinstance(layer, layers.BatchNormalization):
            layer.trainable = True
        else:
            layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
