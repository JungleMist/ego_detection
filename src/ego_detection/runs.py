"""Timestamped output locations and compact invocation records."""

from __future__ import annotations

import json
import re
import shlex
import sys
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = PROJECT_ROOT / "outputs"


def now_local() -> datetime:
    return datetime.now().astimezone()


def timestamp() -> dict[str, str]:
    local = now_local()
    return {"local": local.isoformat(timespec="seconds"),
            "utc": local.astimezone(timezone.utc).isoformat(timespec="seconds")}


def pipeline_name(config: Path) -> str:
    name = re.sub(r"[^a-zA-Z0-9_-]+", "_", config.stem).strip("_")
    if not name:
        raise ValueError(f"invalid pipeline name from config: {config}")
    return name


def new_run_dir(pipeline: str, *, at: datetime | None = None,
                output_root: Path = OUTPUT_ROOT) -> Path:
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", pipeline):
        raise ValueError(f"invalid pipeline name: {pipeline}")
    local = (at or now_local()).astimezone()
    minute = local.strftime("%Y%m%d%H%M")
    parent = output_root / local.strftime("%Y%m%d") / pipeline
    candidate = parent / minute
    suffix = 2
    while candidate.exists():
        candidate = parent / f"{minute}-{suffix:02d}"
        suffix += 1
    return candidate


def invocation() -> str:
    return shlex.join(getattr(sys, "orig_argv", [sys.executable, *sys.argv]))


def write_record(run_dir: Path, *, pipeline: str, parameters: dict,
                 outputs: dict, status: str, started_at: dict[str, str],
                 error: str | None = None, record_path: Path | None = None) -> Path:
    record = {"pipeline": pipeline, "run_dir": str(run_dir.resolve()),
              "started_at": started_at, "finished_at": timestamp(),
              "command": invocation(), "parameters": parameters,
              "outputs": outputs, "status": status}
    if error is not None:
        record["error"] = error
    path = record_path or run_dir / "run_record.json"
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path
