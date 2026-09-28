"""Install pinned NVIDIA CUDA 12.8 compiler components inside a uv venv."""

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


# NVIDIA redistrib_12.8.1.json, Linux x86-64 entries.
BASE_URL = "https://developer.download.nvidia.com/compute/cuda/redist"
COMPONENTS = {
    "cuda_nvcc": ("12.8.93", "9961b3484b6b71314063709a4f9529654f96782ad39e72bf1e00f070db8210d3"),
    "cuda_cudart": ("12.8.90", "8d566b5fe745c46842dc16945cf36686227536decd2302c372be86da37faca68"),
    "cuda_cccl": ("12.8.90", "0740e9e01e4f15e17c5ab8d68bba4f8ec0eb6b84edccba4ac45112d2d2174e4b"),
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


def install(venv: Path, cuda_home: Path | None = None) -> None:
    if not (venv / "pyvenv.cfg").is_file():
        raise RuntimeError(f"uv virtual environment missing: {venv}")
    cuda_home = cuda_home if cuda_home is not None else venv / "cuda"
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
        for required in ("bin/nvcc", "include/cuda_runtime.h", "include/cuda/std", "lib64/libcudart.so"):
            if not (stage / required).exists():
                raise RuntimeError(f"CUDA component missing after extraction: {required}")
        (stage / marker.name).write_text(json.dumps(expected, indent=2) + "\n")
        os.replace(stage, cuda_home)
    print(f"CUDA compiler installed at {cuda_home}")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        raise SystemExit("usage: install_cuda_toolkit_cu128.py PATH_TO_UV_VENV [CUDA_DIRECTORY]")
    install(Path(sys.argv[1]).resolve(),
            Path(sys.argv[2]).resolve() if len(sys.argv) == 3 else None)
