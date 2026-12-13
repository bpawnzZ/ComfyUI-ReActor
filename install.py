import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import hashlib
import re
import subprocess
import os, sys

try:
    from importlib.metadata import distribution as _get_dist, PackageNotFoundError
except ImportError:
    # Для старых версий Python, если используется бэкпорт или pkg_resources
    try:
        from importlib_metadata import distribution as _get_dist, PackageNotFoundError
    except ImportError:
        from pkg_resources import get_distribution as _get_dist
        PackageNotFoundError = Exception  # Заглушка для совместимости

from tqdm import tqdm
import urllib.error
import urllib.request
from packaging import version as pv
try:
    from folder_paths import models_dir
except:
    from pathlib import Path
    models_dir = os.path.join(Path(__file__).parents[2], "models")

sys.path.append(os.path.dirname(os.path.realpath(__file__)))

req_file = os.path.join(os.path.dirname(os.path.realpath(__file__)), "requirements.txt")

model_url = "https://huggingface.co/datasets/Gourieff/ReActor/resolve/main/models/inswapper_128.onnx"
model_name = os.path.basename(model_url)
models_dir_path = os.path.join(models_dir, "insightface")
model_path = os.path.join(models_dir_path, model_name)

def run_pip(*args):
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-warn-script-location", *args])

def distribution(package_name: str):
    try:
        return _get_dist(package_name)
    except (PackageNotFoundError, Exception):
        return None

def is_installed (
        package: str, version: str = None, strict: bool = True
):
    has_package = None
    try:
        has_package = distribution(package)
        if has_package is not None:
            if version is not None:
                installed_version = has_package.version
                if (installed_version != version and strict == True) or (pv.parse(installed_version) < pv.parse(version) and strict == False):
                    return False
                else:
                    return True
            else:
                return True
        else:
            return False
    except Exception as e:
        print(f"Status: {e}")
        return False
    
def download(url, path, name):
    try:
        with urllib.request.urlopen(url, timeout=10) as request:
            total = int(request.headers.get('Content-Length', 0))
            with tqdm(
                total=total,
                desc=f'[ReActor] Downloading {name} to {path}',
                unit='B',
                unit_scale=True,
                unit_divisor=1024,
            ) as progress:
                with open(path, 'wb') as out_file:
                    while chunk := request.read(8192):
                        out_file.write(chunk)
                        progress.update(len(chunk))
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        print(f'[ReActor] Network error, skipping download of {name}: {e}')
        if os.path.exists(path):
            try:
                os.remove(path)
            except OSError as remove_err:
                print(
                    f'[ReActor] Failed to remove partial file {path}:'
                    f' {remove_err}'
                )

if not os.path.exists(models_dir_path):
    os.makedirs(models_dir_path)


# Size + hash of the upstream file, so a truncated or LFS-pointer download is caught here
# instead of surfacing later as a swap that silently does nothing. Same file and hash the
# A1111 FaceSwapLab box verifies.
INSWAPPER_SIZE = 554253681
INSWAPPER_SHA256 = "e4a3f08c753cb72d04e10aa0f7dbe3deebbf39567d4ead6dce08e98aa49e16af"


def inswapper_is_intact(path):
    if not os.path.exists(path) or os.path.getsize(path) != INSWAPPER_SIZE:
        return False
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest() == INSWAPPER_SHA256


def ensure_inswapper():
    """Idempotent: a verified file is left alone, anything else is replaced and re-verified."""
    if inswapper_is_intact(model_path):
        return
    if os.path.exists(model_path):
        print(f"[ReActor] {model_name} is the wrong size or hash, replacing it")
        os.remove(model_path)
    download(model_url, model_path, model_name)
    if not inswapper_is_intact(model_path):
        raise RuntimeError(
            f"[ReActor] {model_name} failed verification after download "
            f"(size={os.path.getsize(model_path) if os.path.exists(model_path) else 0}, "
            f"expected {INSWAPPER_SIZE}). Delete it and retry."
        )


ensure_inswapper()

# Provisioning hook: `python install.py --verify-only` proves the swap model is intact
# without touching pip or the network. Used by the box postcheck.
if "--verify-only" in sys.argv:
    print(f"[ReActor] {model_name} verified: {model_path}")
    sys.exit(0)

with open(req_file) as file:
    try:
        ort = "onnxruntime-gpu"
        import torch
        cuda_version = None
        if torch.cuda.is_available():
            cuda_version = torch.version.cuda
            print(f"CUDA {cuda_version}")
        elif torch.backends.mps.is_available() or hasattr(torch,'dml') or hasattr(torch,'privateuseone'):
            ort = "onnxruntime"
        # Pin the wheel to the CUDA/torch the venv actually runs. Asking pip for the newest
        # onnxruntime-gpu lands on a build needing a newer CUDA (or cuDNN) than is present, and
        # the failure is SILENT: ORT reports CUDAExecutionProvider as "available" but cannot
        # create it, falls back to the CPU provider, and every swap crawls. Pin instead.
        torch_ver = pv.parse(torch.torch_version.__version__.split("+")[0])
        if cuda_version is not None and float(cuda_version) >= 12 and torch_ver <= pv.parse("2.2.0"):
            ort_version = "1.17.0"
        elif cuda_version is not None and float(cuda_version) >= 12:
            ort_version = "1.22.0"
        else:
            ort_version = "1.16.1"
        if not is_installed(ort, ort_version, False):
            run_pip(f"{ort}=={ort_version}")
    except Exception as e:
        print(e)
        print(f"Warning: Failed to install {ort}, ReActor will not work.")
        raise e
    strict = True
    for package in file:
        package_version = None
        try:
            package = package.strip()
            if "==" in package:
                package_version = package.split('==')[1]
            elif ">=" in package:
                package_version = package.split('>=')[1]
                strict = False
            # Distribution lookup needs the bare name: passing "albumentations>=1.4.16"
            # raises PackageNotFoundError, which made every >= requirement re-run pip on
            # every boot and drag in fresh transitive versions.
            package_name = re.split(r"[<>=!~\[; ]", package, 1)[0]
            if not is_installed(package_name,package_version,strict):
                run_pip(package)
        except Exception as e:
            print(e)
            print(f"Warning: Failed to install {package}, ReActor will not work.")
            raise e


def report_ort_providers():
    """Prove the swap will run on the GPU, and say how to fix it when it will not.

    `get_available_providers()` is not proof: a venv missing cuDNN 9 still lists
    CUDAExecutionProvider, then fails to *create* it and silently swaps on the CPU. So build a
    two-node model in memory and create a real CUDA session. That is the difference between
    "looks fine" and the ~29s-per-swap CPU silent fallback this node has hit before.
    """
    try:
        import onnxruntime as _ort
    except Exception as error:
        print(f"[ReActor] onnxruntime import failed: {error}")
        return False

    try:
        import onnx
        from onnx import TensorProto, helper

        graph = helper.make_graph(
            [helper.make_node("Add", ["a", "b"], ["c"])],
            "reactor_ort_probe",
            [helper.make_tensor_value_info("a", TensorProto.FLOAT, [1]),
             helper.make_tensor_value_info("b", TensorProto.FLOAT, [1])],
            [helper.make_tensor_value_info("c", TensorProto.FLOAT, [1])],
        )
        model = helper.make_model(
            graph, ir_version=9, opset_imports=[helper.make_opsetid("", 17)]
        )
        _ort.set_default_logger_severity(3)
        session = _ort.InferenceSession(model.SerializeToString(), providers=["CUDAExecutionProvider"])
        if "CUDAExecutionProvider" in session.get_providers():
            print(f"[ReActor] swap provider: GPU  {session.get_providers()}")
            return True
        raise RuntimeError(f"session landed on {session.get_providers()}")
    except Exception as error:
        print(f"[ReActor] WARNING: CUDA provider cannot be created ({error})")
        print("[ReActor]   — face swaps WILL run on the CPU and crawl.")
        print("[ReActor]   fix: pip install onnxruntime-gpu==1.22.0")
        try:
            import os as _os
            import torch as _torch
            cudnn = _os.path.join(_os.path.dirname(_os.path.dirname(_torch.__file__ or "")), "nvidia", "cudnn", "lib")
            if _os.path.isdir(cudnn):
                print("[ReActor]   if it fails on libcudnn.so.9, torch already ships it — put it on the path:")
                print(f"[ReActor]   LD_LIBRARY_PATH={cudnn}")
        except Exception:
            pass
        return False


ort_on_gpu = report_ort_providers()

if "--check-ort" in sys.argv:
    sys.exit(0 if ort_on_gpu else 1)

print("Ok")
