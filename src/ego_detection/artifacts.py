"""Small, shared helpers for reproducible artifact IO."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile


def require(condition, message="artifact invariant failed"):
    """Keep validation active even when Python runs with optimization enabled."""
    if not condition:
        raise ValueError(message)


def file_sha256(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path | str, value, *, compact: bool = False) -> None:
    """Publish complete JSON atomically; concurrent writers use separate files."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp",
                                         delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, ensure_ascii=False, allow_nan=False,
                      indent=None if compact else 2,
                      separators=(",", ":") if compact else None)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
