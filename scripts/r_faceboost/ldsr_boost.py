"""LDSR upscaling for the swap crop — FaceSwapLab's `upscaler_name: LDSR` path.

LDSR is not an ESRGAN .pth: it is a latent-diffusion super-resolution network that needs
the CompVis `ldm` tree (~200 KB) to load. Rather than vendoring that into this fork, we
reuse ComfyUI-Flowty-LDSR's implementation when the pack is installed. If it is missing we
raise with the exact install line — never a silent fallback, because a silent bicubic
fallback is precisely the "blocky pasted face" this exists to fix.

Model file: any LDSR `model.ckpt` (2.0 GB). Search order:
  $REACTOR_LDSR_MODEL  ->  models/upscale_models/{LDSR*,model.ckpt,last.ckpt}
                       ->  models/LDSR/model.ckpt
The pack ships its own `config.yaml`, so only the ckpt is needed.
"""
import glob
import os
import sys

import numpy as np
import torch
from PIL import Image

_PACK_DIRS = ("ComfyUI-Flowty-LDSR", "ComfyUI-Flowty-LDSR-main")
_loaded = {}


def _custom_nodes_dir():
    # <comfy root>/custom_nodes — folder_paths already knows the root.
    import folder_paths
    return os.path.join(os.path.dirname(os.path.abspath(folder_paths.__file__)), "custom_nodes")


def pack_root():
    for name in _PACK_DIRS:
        path = os.path.join(_custom_nodes_dir(), name)
        if os.path.isdir(os.path.join(path, "ldsrlib")):
            return path
    return None


def available():
    return pack_root() is not None


def find_model():
    override = os.environ.get("REACTOR_LDSR_MODEL")
    if override:
        return override if os.path.isfile(override) else None

    import folder_paths
    upscale_dir = folder_paths.get_folder_paths("upscale_models")[0]
    for pattern in ("LDSR*.ckpt", "model.ckpt", "last.ckpt", "*ldsr*.ckpt"):
        hits = sorted(glob.glob(os.path.join(upscale_dir, pattern)))
        if hits:
            return hits[0]

    comfy_root = os.path.dirname(os.path.abspath(folder_paths.__file__))
    fallback = os.path.join(comfy_root, "models", "LDSR", "model.ckpt")
    return fallback if os.path.isfile(fallback) else None


def _get_ldsr():
    """One LDSR instance per process; it reloads the 2 GB ckpt on construction."""
    root = pack_root()
    if root is None:
        raise RuntimeError(
            "LDSR upscaling needs the ComfyUI-Flowty-LDSR pack: "
            "git clone https://github.com/flowtyone/ComfyUI-Flowty-LDSR into custom_nodes")
    model_path = find_model()
    if not model_path:
        raise RuntimeError(
            "No LDSR model found. Put model.ckpt in models/upscale_models or models/LDSR, "
            "or set REACTOR_LDSR_MODEL=/path/to/model.ckpt")
    if model_path in _loaded:
        return _loaded[model_path]

    if root not in sys.path:
        sys.path.insert(0, root)
    from ldsrlib.LDSR import LDSR  # noqa: E402  (needs the pack on sys.path)

    ldsr = LDSR(modelPath=model_path)
    # ponytail: one model per path for the process lifetime — a box uses one LDSR ckpt.
    _loaded[model_path] = ldsr
    return ldsr


def upscale(pil_image, steps=100):
    """4x LDSR upscale of a PIL RGB image, returning PIL RGB."""
    ldsr = _get_ldsr()
    tensor = torch.from_numpy(np.asarray(pil_image.convert("RGB")).astype(np.float32) / 255.0)
    out = ldsr.superResolution(tensor, int(steps))
    array = (out.clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(array)
