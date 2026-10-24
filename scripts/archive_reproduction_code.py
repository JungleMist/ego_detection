#!/usr/bin/env python3
"""Deduplicate historical output-local source code into a Git-managed archive."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from ego_detection.artifacts import file_sha256, write_json
from ego_detection.paths import PROJECT_ROOT


def archive_sources(source, destination, label):
    records = []
    for base, directories, filenames in os.walk(source, followlinks=False):
        folder = Path(base)
        if (folder / "pyvenv.cfg").is_file():
            directories[:] = []
            continue
        directories[:] = sorted(name for name in directories
            if name not in {"maintenance", "__pycache__", ".git", "package_source",
                            "images", "labels", "derived_data", "processed_images",
                            "dataset", "predictions", "checkpoints", "weights"}
            and not name.startswith(".venv") and not name.endswith("_env")
            and name != "site-packages" and not (folder / name).is_symlink())
        for filename in sorted(filenames):
            path = folder / filename
            if filename.startswith("._") or path.suffix not in {".py", ".sh"} or path.is_symlink():
                continue
            digest = file_sha256(path)
            relative = Path("sources") / (digest + path.suffix)
            target = destination / relative
            if target.exists():
                if file_sha256(target) != digest:
                    raise ValueError(f"archive object changed: {target}")
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(path.read_bytes())
            records.append({"original_path": "outputs/" + str(path.relative_to(source)),
                            "sha256": digest, "archive": str(relative)})
    write_json(destination / f"{label}.json", {"origin": label, "files": records})
    return records


def check_archive(destination):
    total = 0
    for catalog in sorted(destination.glob("*.json")):
        for record in json.loads(catalog.read_text()).get("files", []):
            path = (destination / record["archive"]).resolve()
            if destination.resolve() not in path.parents or file_sha256(path) != record["sha256"]:
                raise ValueError(f"invalid archived source: {catalog}: {record['original_path']}")
            total += 1
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--label", default="local")
    parser.add_argument("--destination", type=Path, default=PROJECT_ROOT / "research/legacy")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        print(f"Verified {check_archive(args.destination)} archived source records")
    elif args.source:
        if args.destination.resolve().is_relative_to(args.source.resolve()):
            parser.error("archive must be outside the source tree")
        if not args.label.replace("_", "").replace("-", "").isalnum():
            parser.error("label must contain only letters, digits, underscores and hyphens")
        print(f"Archived {len(archive_sources(args.source, args.destination, args.label))} source records")
    else:
        parser.error("provide --source or --check")


if __name__ == "__main__":
    main()
