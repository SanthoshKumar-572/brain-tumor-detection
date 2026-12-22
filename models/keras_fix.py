"""
Fix .keras files saved on Windows.

Keras on Windows writes HDF5 weight keys with backslash separators
(e.g. ``layers\\conv2d/vars/0`` instead of ``layers/conv2d/vars/0``).
On Linux the loader then cannot find any layer weights and fails with
"Layer 'conv_block1_1' expected 1 variables, but received 0 variables".
This helper rewrites the weights file inside the .keras zip with
forward-slash keys so the model loads on Linux/Render.
"""

import io
import zipfile
from pathlib import Path


def _weights_have_backslash_keys(weights_bytes: bytes) -> bool:
    import h5py

    found = False

    def visit(name, _obj):
        nonlocal found
        if "\\" in name:
            found = True

    with h5py.File(io.BytesIO(weights_bytes), "r") as f:
        f.visititems(visit)
    return found


def _rewrite_weights(weights_bytes: bytes) -> bytes:
    import h5py

    out = io.BytesIO()
    with h5py.File(io.BytesIO(weights_bytes), "r") as src, h5py.File(out, "w") as dst:
        for key, value in src.attrs.items():
            dst.attrs[key] = value

        def visit(name, obj):
            fixed = name.replace("\\", "/")
            if isinstance(obj, h5py.Dataset):
                dataset = dst.create_dataset(fixed, data=obj[()])
                for key, value in obj.attrs.items():
                    dataset.attrs[key] = value
            else:
                group = dst.require_group(fixed)
                for key, value in obj.attrs.items():
                    group.attrs[key] = value

        src.visititems(visit)
    return out.getvalue()


def fixed_keras_path(model_path: Path, cache_dir: Path) -> Path:
    """Return a loadable path: original if fine, else a fixed copy in cache_dir."""
    if model_path.suffix != ".keras":
        return model_path
    try:
        with zipfile.ZipFile(model_path) as zf:
            names = zf.namelist()
            weights_name = next(
                (n for n in names if n.endswith("model.weights.h5")), None
            )
            if weights_name is None:
                return model_path
            weights = zf.read(weights_name)
            if not _weights_have_backslash_keys(weights):
                return model_path
            fixed_weights = _rewrite_weights(weights)
            cache_dir.mkdir(parents=True, exist_ok=True)
            fixed_path = cache_dir / model_path.name
            with zipfile.ZipFile(fixed_path, "w", zipfile.ZIP_DEFLATED) as out:
                for item in zf.infolist():
                    data = fixed_weights if item.filename == weights_name else zf.read(item.filename)
                    out.writestr(item.filename, data)
            return fixed_path
    except Exception:
        # Never block loading because of the fix attempt; let Keras report
        # the real error from the original file.
        return model_path
