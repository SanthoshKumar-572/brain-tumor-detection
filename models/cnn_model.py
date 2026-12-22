"""
Custom 4-block CNN classifier for Brain Tumor MRI classification.
Expects float32 inputs normalized to [0.0, 1.0].
"""

import tensorflow as tf
from tensorflow.keras import layers, models


def build_cnn_model(
    input_shape: tuple[int, int, int] = (224, 224, 3),
    num_classes: int = 4,
    learning_rate: float = 1e-3,
    dropout_rate: float = 0.4,
) -> tf.keras.Model:
    """Build and compile the custom CNN architecture."""
    inputs = layers.Input(shape=input_shape, name="mri_input")

    x = layers.Conv2D(32, (3, 3), padding="same", use_bias=False, name="conv_block1_1")(inputs)
    x = layers.BatchNormalization(name="bn_block1_1")(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Conv2D(64, (3, 3), padding="same", use_bias=False, name="conv_block2_1")(x)
    x = layers.BatchNormalization(name="bn_block2_1")(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Conv2D(128, (3, 3), padding="same", use_bias=False, name="conv_block3_1")(x)
    x = layers.BatchNormalization(name="bn_block3_1")(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Conv2D(256, (3, 3), padding="same", use_bias=False, name="last_conv")(x)
    x = layers.BatchNormalization(name="bn_last_conv")(x)
    x = layers.Activation("relu", name="last_conv_relu")(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)

    x = layers.Dense(128, activation="relu", name="fc1")(x)
    x = layers.Dropout(dropout_rate, name="dropout_head")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="Custom_CNN")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
