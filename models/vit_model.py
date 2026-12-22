"""
Vision Transformer (ViT) implementation in Keras for Brain Tumor MRI classification.
Architecture choice:
  A compact patch-based ViT (patch_size=16, embed_dim=64, 4 encoder layers, 4 heads)
  captures global long-range spatial relationships across the entire brain slice,
  complementing local convolutional inductive biases in CNN/ResNet50/EfficientNetB0.
  Because ViT lacks spatial 2D conv feature maps for standard Grad-CAM, explainability
  uses Attention Rollout across the MultiHeadAttention blocks (`vit_mha_*`).
"""

import tensorflow as tf
from tensorflow.keras import layers, models


@tf.keras.utils.register_keras_serializable(package="BrainTumorViT")
class PatchExtract(layers.Layer):
    """Split an image tensor into non-overlapping flattened patches."""

    def __init__(self, patch_size: int = 16, **kwargs):
        super().__init__(**kwargs)
        self.patch_size = patch_size

    def call(self, images):
        batch_size = tf.shape(images)[0]
        patches = tf.image.extract_patches(
            images=images,
            sizes=[1, self.patch_size, self.patch_size, 1],
            strides=[1, self.patch_size, self.patch_size, 1],
            rates=[1, 1, 1, 1],
            padding="VALID",
        )
        patch_dims = patches.shape[-1]
        return tf.reshape(patches, [batch_size, -1, patch_dims])

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"patch_size": self.patch_size})
        return cfg


@tf.keras.utils.register_keras_serializable(package="BrainTumorViT")
class PatchEncoder(layers.Layer):
    """Linearly project flattened patches and add learnable positional embeddings."""

    def __init__(self, num_patches: int, projection_dim: int, **kwargs):
        super().__init__(**kwargs)
        self.num_patches = num_patches
        self.projection_dim = projection_dim
        self.projection = layers.Dense(units=projection_dim)
        self.position_embedding = layers.Embedding(
            input_dim=num_patches, output_dim=projection_dim
        )

    def call(self, patches):
        positions = tf.range(start=0, limit=self.num_patches, delta=1)
        return self.projection(patches) + self.position_embedding(positions)

    def get_config(self):
        cfg = super().get_config()
        cfg.update(
            {
                "num_patches": self.num_patches,
                "projection_dim": self.projection_dim,
            }
        )
        return cfg


def build_vit_model(
    input_shape: tuple[int, int, int] = (224, 224, 3),
    num_classes: int = 4,
    patch_size: int = 16,
    projection_dim: int = 64,
    num_heads: int = 4,
    transformer_layers: int = 4,
    mlp_head_units: tuple[int, ...] = (128, 64),
    learning_rate: float = 5e-4,
    dropout_rate: float = 0.2,
) -> tf.keras.Model:
    """Build and compile the Keras Vision Transformer classifier."""
    img_h, img_w = input_shape[0], input_shape[1]
    if img_h % patch_size != 0 or img_w % patch_size != 0:
        raise ValueError(
            f"Image dimensions {img_h}x{img_w} must be divisible by patch_size={patch_size}."
        )

    num_patches = (img_h // patch_size) * (img_w // patch_size)
    inputs = layers.Input(shape=input_shape, name="mri_input")

    patches = PatchExtract(patch_size=patch_size, name="patch_extract")(inputs)
    encoded_patches = PatchEncoder(
        num_patches=num_patches, projection_dim=projection_dim, name="patch_encoder"
    )(patches)

    x = encoded_patches
    for idx in range(transformer_layers):
        x1 = layers.LayerNormalization(epsilon=1e-6, name=f"vit_ln1_{idx}")(x)
        attn_output = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=projection_dim // num_heads,
            dropout=0.1,
            name=f"vit_mha_{idx}",
        )(x1, x1)
        x2 = layers.Add(name=f"vit_skip1_{idx}")([attn_output, x])

        x3 = layers.LayerNormalization(epsilon=1e-6, name=f"vit_ln2_{idx}")(x2)
        x3 = layers.Dense(projection_dim * 2, activation="gelu", name=f"vit_mlp1_{idx}")(x3)
        x3 = layers.Dropout(0.1)(x3)
        x3 = layers.Dense(projection_dim, name=f"vit_mlp2_{idx}")(x3)
        x3 = layers.Dropout(0.1)(x3)
        x = layers.Add(name=f"vit_skip2_{idx}")([x3, x2])

    x = layers.LayerNormalization(epsilon=1e-6, name="vit_final_ln")(x)
    x = layers.GlobalAveragePooling1D(name="vit_gap")(x)
    x = layers.Dropout(dropout_rate)(x)

    for idx, units in enumerate(mlp_head_units):
        x = layers.Dense(units, activation="gelu", name=f"vit_head_dense_{idx}")(x)
        x = layers.Dropout(dropout_rate)(x)

    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="ViT_Classifier")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
