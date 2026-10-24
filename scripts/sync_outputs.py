#!/usr/bin/env python3
"""Manually mirror server artifacts without deleting local-only experiments."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import time
import uuid

from ego_detection.artifacts import write_json
from ego_detection.paths import PROJECT_ROOT, relocate


def relocate_links(outputs, root=PROJECT_ROOT, *, lightweight=False):
    """Repair imported project/external links while preserving metadata bytes."""
    changed = []
    pending = [Path(outputs)]
    while pending:
        folder = pending.pop()
        with os.scandir(folder) as entries:
            for entry in entries:
                if entry.name in {"maintenance", "__pycache__", ".rsync-partial"} or entry.name.startswith(".venv"):
                    continue
                if lightweight and entry.name in {"images", "labels", "derived_data", "processed_images", "dataset"}:
                    continue
                path = Path(entry.path)
                if entry.is_symlink():
                    target = os.readlink(path)
                    mapped = relocate(target, root)
                    if mapped == target:
                        continue
                    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.link")
                    try:
                        temporary.symlink_to(os.path.relpath(mapped, path.parent))
                        os.replace(temporary, path)
                    finally:
                        temporary.unlink(missing_ok=True)
                    changed.append({"path": str(path), "original_target": target,
                                    "mapped_target": mapped})
                elif entry.is_dir(follow_symlinks=False):
                    pending.append(path)
    return changed


def command(remote, source, destination, backup, *, apply=False, checksum=False, lightweight=False, include_weights=False):
    result = ["rsync", "-arz", "--partial-dir=.rsync-partial", "--stats", "--timeout=180", "--backup",
              f"--backup-dir={backup}", "--exclude=.venv/", "--exclude=*_env/",
              "--exclude=__pycache__/", "--exclude=.DS_Store", "--exclude=._*",
              "--exclude=maintenance/", "--exclude=external/", "--exclude=.rsync-partial/",
              "-e", "ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=30"]
    if not include_weights:
        result.insert(2, "--exclude=*.pt*")
    if lightweight:
        for pattern in ("*.ckpt", "*.pkl", "*.onnx", "*.engine",
                        "*.torchscript", "*.npy", "*.npz", "images/", "labels/",
                        "dataset/", "derived_data/", "processed_images/", "package_source/",
                        ".numba_cache/", ".matplotlib/", "*.nbc", "*.nbi"):
            result.append(f"--exclude={pattern}")
    if not apply:
        result += ["--dry-run", "--itemize-changes"]
    if checksum:
        result.append("--checksum")
    return result + [f"{remote}:{source.rstrip('/')}/", str(destination) + "/"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote", default="sujunhang@3090-server")
    parser.add_argument("--remote-project", default="/home/sujunhang/ego_detection")
    parser.add_argument("--apply", action="store_true", help="perform the previewed transfers")
    parser.add_argument("--checksum", action="store_true", help="compare file contents, including old files")
    parser.add_argument("--include-weights", action="store_true", help="explicitly include .pt* files; excluded by default")
    parser.add_argument("--lightweight", action="store_true", help="sync configuration, logs, metrics and predictions; defer model binaries and datasets")
    parser.add_argument("--include-external", action="store_true", help="also mirror the two known external RF-DETR stores")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_.@-]+", args.remote) or not re.fullmatch(r"/[A-Za-z0-9_./-]+", args.remote_project):
        parser.error("invalid remote host or project path")
    outputs = PROJECT_ROOT / "outputs"
    audit = outputs / "maintenance" / datetime.now().strftime("sync_%Y%m%d_%H%M%S_%f")
    audit.mkdir(parents=True, exist_ok=False)
    transfers = [(args.remote_project + "/outputs", outputs)]
    if args.include_external:
        transfers.extend((f"/mnt/public/sujunhang/ego_detection/{name}", outputs / "external" / name)
                         for name in ("rfdetr_search", "inference_optimization"))
    commands = [command(args.remote, source, destination, audit / "conflicts" / str(index),
                        apply=args.apply, checksum=args.checksum, lightweight=args.lightweight, include_weights=args.include_weights)
                for index, (source, destination) in enumerate(transfers)]
    if args.apply:
        for _, destination in transfers:
            destination.parent.mkdir(parents=True, exist_ok=True)
    write_json(audit / "plan.json", {"apply": args.apply, "commands": commands})

    def transfer(index):
        with (audit / f"rsync-{index}.log").open("w") as log:
            for attempt in range(3):
                log.write(f"Attempt {attempt + 1}\n")
                log.flush()
                code = subprocess.run(commands[index], stdout=log, stderr=subprocess.STDOUT).returncode
                if code == 0:
                    return code
                if attempt < 2:
                    time.sleep(15)
            return code

    # Separate sources have separate destinations; the main transfer excludes external/.
    with ThreadPoolExecutor(max_workers=3) as pool:
        codes = list(pool.map(transfer, range(len(commands))))
    if args.apply and all(code == 0 for code in codes):
        write_json(audit / "link_relocations.json", relocate_links(outputs, lightweight=args.lightweight))
    write_json(audit / "result.json", {"exit_codes": codes,
               "status": "completed" if all(code == 0 for code in codes) else "failed"})
    print(f"{'Sync' if args.apply else 'Preview'} logs: {audit}")
    raise SystemExit(max(codes))


if __name__ == "__main__":
    main()
