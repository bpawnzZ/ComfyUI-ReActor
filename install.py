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
        if cuda_version is not None and float(cuda_version)>=12 and torch.torch_version.__version__ <= "2.2.0": # CU12.x and torch<=2.2.0
            print(f"Torch: {torch.torch_version.__version__}")
            if not is_installed(ort,"1.17.0",False):
                run_pip(ort,"--extra-index-url", "https://aiinfra.pkgs.visualstudio.com/PublicPackages/_packaging/onnxruntime-cuda-12/pypi/simple/")
        elif cuda_version is not None and float(cuda_version)>=12 and torch.torch_version.__version__ >= "2.4.0" : # CU12.x and latest torch
            print(f"Torch: {torch.torch_version.__version__}")
            if not is_installed(ort,"1.20.1",False): # latest ort-gpu
                run_pip(ort,"-U")
        elif not is_installed(ort,"1.16.1",False):
            run_pip(ort, "-U")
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
print("Ok")
