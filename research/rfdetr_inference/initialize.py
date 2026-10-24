#!/usr/bin/env python3
"""Create an isolated replay directory from a frozen plan and partition."""

import argparse
import json
from pathlib import Path
import shutil

from ego_detection.artifacts import file_sha256
from ego_detection.paths import project_path


def initialize(config: Path, work: Path):
    plan = json.loads(config.read_text())
    partition = project_path(plan["validation_partition"]["path"])
    if file_sha256(partition) != plan["validation_partition"]["sha256"]:
        raise ValueError("frozen partition SHA256 mismatch")
    work.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(config, work / "plan.json")
    shutil.copyfile(partition, work / "partition.json")
    (work / "artifacts").mkdir()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    arguments = parser.parse_args()
    initialize(arguments.config, arguments.work_dir)
    print(f"Prepared isolated replay: {arguments.work_dir}")
