#!/usr/bin/env python3
"""Move a stopped virtual environment out of outputs and repair its launchers."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil


def relocate_environment(source, destination, *, compatibility_link=True):
    source, destination = source.absolute(), destination.absolute()
    if source.is_symlink() or not (source / "pyvenv.cfg").is_file():
        raise ValueError("source must be a physical Python virtual environment")
    if destination.exists() or destination.is_symlink() or source in destination.parents:
        raise FileExistsError(f"unsafe or existing destination: {destination}")
    # Linux processes expose their interpreter through /proc. Refuse a live environment.
    proc = Path("/proc")
    if proc.is_dir():
        for item in proc.iterdir():
            if not item.name.isdigit() or int(item.name) == os.getpid():
                continue
            try:
                command = (item / "cmdline").read_bytes().split(b"\0")
                executable = command[0].decode(errors="replace") if command else ""
                if executable.startswith(str(source) + "/"):
                    raise RuntimeError(f"virtual environment is in use by process {item.name}")
            except (PermissionError, FileNotFoundError, ProcessLookupError):
                continue
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(source), destination)
    candidates = list((destination / "bin").glob("*")) + list(destination.glob("lib/python*/site-packages/*.pth"))
    for path in candidates:
        if not path.is_file() or path.is_symlink() or path.stat().st_size > 1024 * 1024:
            continue
        try:
            text = path.read_text()
        except (UnicodeError, OSError):
            continue
        changed = text.replace(str(source), str(destination))
        if changed != text:
            path.write_text(changed)
    if compatibility_link:
        source.symlink_to(os.path.relpath(destination, source.parent), target_is_directory=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--no-compatibility-link", action="store_true")
    args = parser.parse_args()
    relocate_environment(args.source, args.destination,
                         compatibility_link=not args.no_compatibility_link)
    print(f"Moved {args.source} to {args.destination}")


if __name__ == "__main__":
    main()
