"""
ResNet50 transfer learning & two-stage fine-tuning model for Brain Tumor MRI classification.
Expects float32 inputs in [0.0, 1.0]; scales and applies ResNet50 preprocessing internally.
"""

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess


@tf.keras.utils.register_keras_serializable(package="BrainTumorResNet")
class ResNetScaleLayer(layers.Layer):
    """Convert [0, 1] RGB inputs to ImageNet BGR zero-centered ResNet50 inputs."""

    def call(self, inputs):
        return resnet_preprocess(inputs * 255.0)


def build_resnet50_model(
    input_shape: tuple[int, int, int] = (224, 224, 3),
    num_classes: int = 4,
    learning_rate: float = 1e-3,
    dropout_rate: float = 0.4,
) -> tuple[tf.keras.Model, list[str]]:
    """
    Build ResNet50 with flattened backbone layers on top of ResNetScaleLayer so Grad-CAM
    can access `conv5_block3_out` directly. Returns (model, backbone_layer_names).
    """
    inputs = layers.Input(shape=input_shape, name="mri_input")
    scaled = ResNetScaleLayer(name="resnet_preprocess")(inputs)

    base = ResNet50(
        include_top=False,
        weights="imagenet",
        input_tensor=scaled,
    )
    backbone_names = [layer.name for layer in base.layers if layer.name != "resnet_preprocess"]

    for layer in base.layers:
        if layer.name in backbone_names:
            layer.trainable = False

    x = layers.GlobalAveragePooling2D(name="gap")(base.output)
    x = layers.Dense(256, activation="relu", name="fc1")(x)
    x = layers.Dropout(dropout_rate, name="dropout_head")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="ResNet50_Classifier")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, backbone_names


def unfreeze_resnet_top_layers(
    model: tf.keras.Model,
    backbone_names: list[str],
    unfreeze_from_prefix: str = "conv5_block",
    learning_rate: float = 1e-5,
) -> tf.keras.Model:
    """Stage-2 fine-tuning: unfreeze conv5 layers while keeping BatchNorm frozen."""
    unfreeze = False
    name_set = set(backbone_names)
    for layer in model.layers:
        if layer.name not in name_set:
            continue
        if layer.name.startswith(unfreeze_from_prefix):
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
