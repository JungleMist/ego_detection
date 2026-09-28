"""Install pinned NVIDIA CUDA 13.0 compiler components inside a uv venv."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path


# NVIDIA redistrib_13.0.0.json, Linux x86-64 entries.
BASE_URL = "https://developer.download.nvidia.com/compute/cuda/redist"
COMPONENTS = {
    "cuda_nvcc": ("13.0.48", "cc5ff4a00d3be7c6c86ff740de7672e142ec87fea74e7e46b1b142b59fd2ac51"),
    "cuda_crt": ("13.0.48", "ac444278c0f9d72b4a1b26c3bd9c694f07e1dbdc1e309aac9fd668378692e3e4"),
    "libnvvm": ("13.0.48", "8c5676a65a2e6d13e3c229f025af18677de46c220d77992fe932200fa798b19b"),
    "cuda_cudart": ("13.0.48", "30ffafae23833dafc965cf4e4d034f8553805586959328c64e2c47b3ef3bcd55"),
    "cuda_cccl": ("13.0.50", "1aa6df471ee885f04aa3920d467395b5e5f665a53d206e74b10bb45abe92f3bc"),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, destination: Path, expected_sha256: str) -> None:
    if destination.is_file() and sha256(destination) == expected_sha256:
        return
    temporary = destination.with_suffix(destination.suffix + ".part")
    temporary.unlink(missing_ok=True)
    print(f"Downloading {url}", flush=True)
    try:
        with urllib.request.urlopen(url, timeout=120) as source, temporary.open("wb") as target:
            shutil.copyfileobj(source, target)
        actual = sha256(temporary)
        if actual != expected_sha256:
            raise RuntimeError(f"SHA-256 mismatch for {url}: {actual}")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def install(venv: Path) -> None:
    if not (venv / "pyvenv.cfg").is_file():
        raise RuntimeError(f"uv virtual environment missing: {venv}")
    cuda_home = venv / "cuda"
    marker = cuda_home / ".ego-cuda-components.json"
    expected = {name: {"version": version, "sha256": checksum}
                for name, (version, checksum) in COMPONENTS.items()}
    if marker.is_file() and json.loads(marker.read_text()) == expected:
        if (cuda_home / "bin/nvcc").is_file():
            print(f"CUDA compiler already installed at {cuda_home}")
            return
    if cuda_home.exists():
        raise RuntimeError(f"Existing CUDA directory is not this pinned installation: {cuda_home}")

    cache = venv / ".cuda-archives"
    cache.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".cuda-stage-", dir=venv) as stage_name:
        stage = Path(stage_name)
        for name, (version, checksum) in COMPONENTS.items():
            archive = cache / f"{name}-linux-x86_64-{version}-archive.tar.xz"
            download(f"{BASE_URL}/{name}/linux-x86_64/{archive.name}", archive, checksum)
            # Extract only checksum-verified NVIDIA archives; each has one root.
            subprocess.run(
                ["tar", "-xJf", str(archive), "--strip-components=1", "-C", str(stage)],
                check=True,
            )
        # NVIDIA's cudart component uses lib/; PyTorch extensions expect lib64/.
        (stage / "lib64").symlink_to("lib", target_is_directory=True)
        for required in ("bin/nvcc", "include/crt/host_config.h", "include/cuda_runtime.h",
                         "include/cccl/cuda/std", "lib64/libcudart.so"):
            if not (stage / required).exists():
                raise RuntimeError(f"CUDA component missing after extraction: {required}")
        (stage / marker.name).write_text(json.dumps(expected, indent=2) + "\n")
        os.replace(stage, cuda_home)
    print(f"CUDA compiler installed at {cuda_home}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: install_cuda_toolkit_cu130.py PATH_TO_UV_VENV")
    install(Path(sys.argv[1]).resolve())
