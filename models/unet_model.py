"""
U-Net encoder-decoder segmentation architecture with Dice & IoU metrics.
Trained strictly on datasets with real ground-truth masks (Jun Cheng Figshare).
Expects grayscale float32 MRI slices normalized to [0.0, 1.0] with shape (H, W, 1).
"""

import tensorflow as tf
from tensorflow.keras import layers, models


@tf.keras.utils.register_keras_serializable(package="BrainTumorUNet")
def dice_coefficient(y_true, y_pred, smooth: float = 1e-6):
    y_true_f = tf.reshape(tf.cast(y_true, tf.float32), [-1])
    y_pred_f = tf.reshape(tf.cast(y_pred, tf.float32), [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return (2.0 * intersection + smooth) / (
        tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth
    )


@tf.keras.utils.register_keras_serializable(package="BrainTumorUNet")
def iou_score(y_true, y_pred, smooth: float = 1e-6):
    y_true_f = tf.reshape(tf.cast(y_true, tf.float32), [-1])
    y_pred_f = tf.reshape(tf.cast(y_pred, tf.float32), [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    union = tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) - intersection
    return (intersection + smooth) / (union + smooth)


@tf.keras.utils.register_keras_serializable(package="BrainTumorUNet")
def bce_dice_loss(y_true, y_pred):
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    return bce + (1.0 - dice_coefficient(y_true, y_pred))


def _conv_block(x, filters: int, name_prefix: str):
    x = layers.Conv2D(filters, (3, 3), padding="same", use_bias=False, name=f"{name_prefix}_c1")(x)
    x = layers.BatchNormalization(name=f"{name_prefix}_bn1")(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(filters, (3, 3), padding="same", use_bias=False, name=f"{name_prefix}_c2")(x)
    x = layers.BatchNormalization(name=f"{name_prefix}_bn2")(x)
    x = layers.Activation("relu")(x)
    return x


def build_unet_model(
    input_shape: tuple[int, int, int] = (128, 128, 1),
    base_filters: int = 32,
    learning_rate: float = 1e-3,
) -> tf.keras.Model:
    """Build and compile a 4-level U-Net segmentation model."""
    inputs = layers.Input(shape=input_shape, name="seg_input")

    c1 = _conv_block(inputs, base_filters, "enc1")
    p1 = layers.MaxPooling2D((2, 2))(c1)

    c2 = _conv_block(p1, base_filters * 2, "enc2")
    p2 = layers.MaxPooling2D((2, 2))(c2)

    c3 = _conv_block(p2, base_filters * 4, "enc3")
    p3 = layers.MaxPooling2D((2, 2))(c3)

    c4 = _conv_block(p3, base_filters * 8, "enc4")
    p4 = layers.MaxPooling2D((2, 2))(c4)

    bn = _conv_block(p4, base_filters * 16, "bottleneck")

    u4 = layers.Conv2DTranspose(base_filters * 8, (2, 2), strides=(2, 2), padding="same")(bn)
    u4 = layers.Concatenate()([u4, c4])
    d4 = _conv_block(u4, base_filters * 8, "dec4")

    u3 = layers.Conv2DTranspose(base_filters * 4, (2, 2), strides=(2, 2), padding="same")(d4)
    u3 = layers.Concatenate()([u3, c3])
    d3 = _conv_block(u3, base_filters * 4, "dec3")

    u2 = layers.Conv2DTranspose(base_filters * 2, (2, 2), strides=(2, 2), padding="same")(d3)
    u2 = layers.Concatenate()([u2, c2])
    d2 = _conv_block(u2, base_filters * 2, "dec2")

    u1 = layers.Conv2DTranspose(base_filters, (2, 2), strides=(2, 2), padding="same")(d2)
    u1 = layers.Concatenate()([u1, c1])
    d1 = _conv_block(u1, base_filters, "dec1")

    outputs = layers.Conv2D(1, (1, 1), activation="sigmoid", name="mask_output")(d1)

    model = models.Model(inputs=inputs, outputs=outputs, name="UNet_Segmentation")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=bce_dice_loss,
        metrics=[dice_coefficient, iou_score],
    )
    return model
