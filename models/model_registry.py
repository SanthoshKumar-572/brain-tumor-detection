"""
Lazy singleton registry for trained TensorFlow/Keras models, class indices,
and validation-derived ensemble weights. Models load ONCE per process, never per request.
"""

import gc
import json
from pathlib import Path
import tempfile
import threading
from typing import Any, Optional

import tensorflow as tf

from models.keras_fix import fixed_keras_path

# Import custom serializable layers/losses so tf.keras.models.load_model resolves them
from models.resnet_model import ResNetScaleLayer  # noqa: F401
from models.unet_model import bce_dice_loss, dice_coefficient, iou_score  # noqa: F401
from models.vit_model import PatchEncoder, PatchExtract  # noqa: F401

CLASSIFIER_KEYS = ("cnn", "resnet50", "efficientnetb0", "vit")


class ModelRegistry:
    """Thread-safe singleton holding loaded Keras models and metadata."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._models: dict[str, tf.keras.Model] = {}
        self._class_indices: Optional[dict[str, Any]] = None
        self._ensemble_weights: Optional[dict[str, float]] = None
        self._model_input_sizes: dict[str, tuple[int, int]] = {}

    def _custom_objects(self) -> dict[str, Any]:
        return {
            "ResNetScaleLayer": ResNetScaleLayer,
            "PatchExtract": PatchExtract,
            "PatchEncoder": PatchEncoder,
            "dice_coefficient": dice_coefficient,
            "iou_score": iou_score,
            "bce_dice_loss": bce_dice_loss,
        }

    def get_class_indices(self, saved_models_dir: Path) -> dict[str, Any]:
        with self._lock:
            if self._class_indices is None:
                path = saved_models_dir / "class_indices.json"
                if not path.exists():
                    raise FileNotFoundError(
                        f"Missing {path}. Run dataset preparation and training first."
                    )
                self._class_indices = json.loads(path.read_text(encoding="utf-8"))
            return self._class_indices

    def get_ensemble_weights(self, saved_models_dir: Path) -> dict[str, float]:
        with self._lock:
            if self._ensemble_weights is None:
                path = saved_models_dir / "ensemble" / "weights.json"
                if not path.exists():
                    raise FileNotFoundError(
                        f"Missing ensemble weights at {path}. Run training/evaluation first."
                    )
                payload = json.loads(path.read_text(encoding="utf-8"))
                self._ensemble_weights = {
                    k: float(v) for k, v in payload["weights"].items()
                }
            return self._ensemble_weights

    def get_model(self, model_key: str, saved_models_dir: Path) -> tf.keras.Model:
        with self._lock:
            if model_key in self._models:
                return self._models[model_key]
            # Render free = 512MB: keep only one model in memory.
            if self._models:
                self._models.clear()
                tf.keras.backend.clear_session()
                gc.collect()

            model_dir = saved_models_dir / model_key
            candidates = [
                model_dir / "best_model.keras",
                model_dir / "best_model.h5",
            ]
            model_path = next((p for p in candidates if p.exists()), None)
            if model_path is None:
                raise FileNotFoundError(
                    f"No trained checkpoint found for '{model_key}' under {model_dir}."
                )

            # Models were saved on Windows: HDF5 weight keys contain
            # backslashes, which Linux Keras cannot find. Rewrite to a
            # fixed copy first (no-op for correctly saved files).
            cache_dir = Path(tempfile.gettempdir()) / "fixed_keras_models" / model_key
            load_path = fixed_keras_path(model_path, cache_dir)
            try:
                loaded = tf.keras.models.load_model(
                    str(load_path),
                    custom_objects=self._custom_objects(),
                    compile=False,
                    safe_mode=False,
                )
            except TypeError:
                # Older Keras without safe_mode argument.
                loaded = tf.keras.models.load_model(
                    str(load_path),
                    custom_objects=self._custom_objects(),
                    compile=False,
                )
            self._models[model_key] = loaded
            in_shape = loaded.input_shape
            if isinstance(in_shape, list):
                in_shape = in_shape[0]
            if len(in_shape) == 4 and in_shape[1] and in_shape[2]:
                self._model_input_sizes[model_key] = (int(in_shape[1]), int(in_shape[2]))
            return loaded

    def get_input_size(self, model_key: str, saved_models_dir: Path) -> tuple[int, int]:
        model = self.get_model(model_key, saved_models_dir)
        in_shape = model.input_shape
        if isinstance(in_shape, list):
            in_shape = in_shape[0]
        return (int(in_shape[2]), int(in_shape[1]))

    def available_models(self, saved_models_dir: Path) -> list[str]:
        found: list[str] = []
        for key in (*CLASSIFIER_KEYS, "unet"):
            d = saved_models_dir / key
            if (d / "best_model.keras").exists() or (d / "best_model.h5").exists():
                found.append(key)
        return found

    def clear(self) -> None:
        with self._lock:
            self._models.clear()
            self._class_indices = None
            self._ensemble_weights = None
            self._model_input_sizes.clear()


model_registry = ModelRegistry()
