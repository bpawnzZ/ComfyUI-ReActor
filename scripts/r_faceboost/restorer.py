import sys
import cv2
import numpy as np
import torch
from torchvision.transforms.functional import normalize

try:
    import torch.cuda as cuda
except:
    cuda = None

import comfy.utils
import folder_paths
import comfy.model_management as model_management

from scripts.reactor_logger import logger
from r_basicsr.utils.registry import ARCH_REGISTRY
from r_chainner import model_loading
from reactor_utils import (
    tensor2img,
    img2tensor,
    set_ort_session,
    prepare_cropped_face,
    normalize_cropped_face
)


if cuda is not None:
    if cuda.is_available():
        providers = ["CUDAExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]
else:
    providers = ["CPUExecutionProvider"]


_upscaler_cache = {}


def upscale_crop_learned(cropped_face, upscale_model, device):
    """Enlarge the 128px inswapper crop with a learned upscaler before restore.

    This is FaceSwapLab's `upscaler_name` knob, and the reason its swaps looked sharper:
    4x_foolhardy_Remacri on the fake face, then CodeFormer at 512, instead of a cv2 resize
    into CodeFormer. Returns None on any problem (missing model, load failure) and the
    caller keeps the bicubic path, so a bad name can never break a swap.
    """
    if not upscale_model or upscale_model == "none":
        return None

    if upscale_model == "LDSR":
        return upscale_crop_ldsr(cropped_face, device)

    model_path = folder_paths.get_full_path("upscale_models", upscale_model)
    if not model_path:
        logger.status(f"Upscale model '{upscale_model}' not in models/upscale_models, keeping bicubic")
        return None

    try:
        upscaler = _upscaler_cache.get(model_path)
        if upscaler is None:
            import spandrel

            sd = comfy.utils.load_torch_file(model_path, safe_load=True)
            loaded = spandrel.ModelLoader().load_from_state_dict(sd)
            upscaler = getattr(loaded, "model", loaded).eval()
            # ponytail: one entry per path, kept for the process lifetime. A box runs one
            # face upscaler; make this an LRU if that stops being true.
            _upscaler_cache[model_path] = upscaler
        upscaler = upscaler.to(device)

        crop_t = img2tensor(cropped_face / 255., bgr2rgb=True, float32=True).unsqueeze(0).to(device)
        with torch.no_grad():
            out = upscaler(crop_t).clamp(0, 1)
        return tensor2img(out, rgb2bgr=True, min_max=(0, 1))
    except Exception as error:
        logger.status(f"Learned face upscale failed ({error}), keeping bicubic")
        return None


def upscale_crop_ldsr(cropped_face, device):
    """FaceSwapLab's `upscaler_name: LDSR` — a diffusion super-resolution of the crop.

    Unlike the ESRGAN path this is not a single forward pass: LDSR runs a 100-step DDIM
    loop on the crop (~2-6 s on a 3090 for a 128px square), which is why FaceSwapLab
    defaults its crop upscaler to it. Any failure keeps bicubic.
    """
    from PIL import Image

    from scripts.r_faceboost import ldsr_boost

    try:
        if not ldsr_boost.available():
            logger.status("LDSR boost needs ComfyUI-Flowty-LDSR in custom_nodes, keeping bicubic")
            return None
        pil = Image.fromarray(cv2.cvtColor(cropped_face, cv2.COLOR_BGR2RGB))
        out = ldsr_boost.upscale(pil)
        image = cv2.cvtColor(np.asarray(out), cv2.COLOR_RGB2BGR)
        logger.status(f"LDSR face upscale {cropped_face.shape[1]}x{cropped_face.shape[0]} -> {image.shape[1]}x{image.shape[0]}")
        return image
    except Exception as error:
        logger.status(f"LDSR face upscale failed ({error}), keeping bicubic")
        return None


def get_restored_face(cropped_face,
                      face_restore_model,
                      face_restore_visibility,
                      codeformer_weight,
                      interpolation: str = "Bicubic",
                      upscale_model: str = None):

    if interpolation == "Bicubic":
        interpolate = cv2.INTER_CUBIC
    elif interpolation == "Bilinear":
        interpolate = cv2.INTER_LINEAR
    elif interpolation == "Nearest":
        interpolate = cv2.INTER_NEAREST
    elif interpolation == "Lanczos":
        interpolate = cv2.INTER_LANCZOS4
    
    face_size = 512
    if "1024" in face_restore_model.lower():
        face_size = 1024
    elif "2048" in face_restore_model.lower():
        face_size = 2048

    device = model_management.get_torch_device()

    scale = face_size / cropped_face.shape[0]

    logger.status(f"Boosting the Face with {face_restore_model} | Face Size is set to {face_size} with Scale Factor = {scale} and '{interpolation}' interpolation")

    # fork: learned upscale of the 128px swap first (FaceSwapLab's upscaler_name). Bicubic
    # stays the default; this only fires when a boost upscaler is named on the node.
    upscaled = upscale_crop_learned(cropped_face, upscale_model, device)
    if upscaled is not None:
        cropped_face = cv2.resize(upscaled, (face_size, face_size), interpolation=cv2.INTER_AREA)
    else:
        cropped_face = cv2.resize(cropped_face, (face_size, face_size), interpolation=interpolate)

    # For upscaling the base 128px face, I found bicubic interpolation to be the best compromise targeting antialiasing
    # and detail preservation. Nearest is predictably unusable, Linear produces too much aliasing, and Lanczos produces
    # too many hallucinations and artifacts/fringing.

    model_path = folder_paths.get_full_path("facerestore_models", face_restore_model)

    cropped_face_t = img2tensor(cropped_face / 255., bgr2rgb=True, float32=True)
    normalize(cropped_face_t, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=True)
    cropped_face_t = cropped_face_t.unsqueeze(0).to(device)

    try:

        with torch.no_grad():

            if ".onnx" in face_restore_model:  # ONNX models

                ort_session = set_ort_session(model_path, providers=providers)
                ort_session_inputs = {}
                facerestore_model = ort_session

                for ort_session_input in ort_session.get_inputs():
                    if ort_session_input.name == "input":
                        cropped_face_prep = prepare_cropped_face(cropped_face)
                        ort_session_inputs[ort_session_input.name] = cropped_face_prep
                    if ort_session_input.name == "weight":
                        weight = np.array([1], dtype=np.double)
                        ort_session_inputs[ort_session_input.name] = weight

                output = ort_session.run(None, ort_session_inputs)[0][0]
                restored_face = normalize_cropped_face(output)

            else:  # PTH models

                if "codeformer" in face_restore_model.lower():
                    codeformer_net = ARCH_REGISTRY.get("CodeFormer")(
                        dim_embd=512,
                        codebook_size=1024,
                        n_head=8,
                        n_layers=9,
                        connect_list=["32", "64", "128", "256"],
                    ).to(device)
                    checkpoint = torch.load(model_path)["params_ema"]
                    codeformer_net.load_state_dict(checkpoint)
                    facerestore_model = codeformer_net.eval()
                else:
                    sd = comfy.utils.load_torch_file(model_path, safe_load=True)
                    facerestore_model = model_loading.load_state_dict(sd).eval()
                    facerestore_model.to(device)

                output = facerestore_model(cropped_face_t, w=codeformer_weight)[
                    0] if "codeformer" in face_restore_model.lower() else facerestore_model(cropped_face_t)[0]
                restored_face = tensor2img(output, rgb2bgr=True, min_max=(-1, 1))

        del output
        torch.cuda.empty_cache()

    except Exception as error:

        print(f"\tFailed inference: {error}", file=sys.stderr)
        restored_face = tensor2img(cropped_face_t, rgb2bgr=True, min_max=(-1, 1))

    if face_restore_visibility < 1:
        restored_face = cropped_face * (1 - face_restore_visibility) + restored_face * face_restore_visibility

    restored_face = restored_face.astype("uint8")
    return restored_face, scale
