from pathlib import Path
import fcntl
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime

ROOT = Path("/home/sujunhang/ego_detection")
QUEUE = Path(__file__).resolve().parent
PREVIOUS = ROOT / "outputs/20261020/deformable_detr_r50_adamw_80e_960p_accum64_es5_aug/202610200851"
CONFIG = ROOT / "configs/experiments/faster_rcnn/faster_rcnn_r50_fpn_giou_adamw_80e_960p_accum64_es5_aug.py"
PYTHON = ROOT / ".venv/bin/python"


def state(status, **extra):
    data = dict(status=status, updated_at=datetime.now().astimezone().isoformat(),
                queue_pid=os.getpid(), prerequisite=str(PREVIOUS), config=str(CONFIG), **extra)
    pending = QUEUE / "status.tmp"
    pending.write_text(json.dumps(data, indent=2) + "\n")
    pending.replace(QUEUE / "status.json")
    print(json.dumps(data), flush=True)


def previous_processes():
    found = []
    for path in Path("/proc").iterdir():
        if not path.name.isdigit():
            continue
        try:
            args = (path / "cmdline").read_bytes().split(b"\0")
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        if any(str(PREVIOUS).encode() in arg for arg in args):
            found.append(int(path.name))
    return found


def verify_config():
    from mmengine.config import Config
    actual = json.dumps(Config.fromfile(str(CONFIG)).to_dict(), sort_keys=True)
    if actual != (QUEUE / "expected_config.json").read_text():
        raise RuntimeError("Resolved configuration changed after validation; refusing to launch")


def main():
    os.chdir(ROOT)
    os.environ["PATH"] = str(Path.home() / ".local/bin") + os.pathsep + os.environ["PATH"]
    os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3,4,5,6,7"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    with (QUEUE / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (QUEUE / "launch.json").exists():
            raise RuntimeError("This queue has already launched a run")
        verify_config()
        state("waiting_for_deformable", prerequisite_pids=previous_processes())
        while previous_processes():
            time.sleep(30)
        manifest = json.loads((PREVIOUS / "manifest.json").read_text())
        if manifest["status"] != "completed":
            state("blocked_prerequisite_failed", prerequisite_status=manifest["status"])
            return 2
        state("waiting_for_idle_gpus")
        while True:
            result = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                                    capture_output=True, text=True, check=True)
            if not result.stdout.strip():
                break
            time.sleep(30)
        verify_config()
        stamp = datetime.now().astimezone()
        run_dir = ROOT / "outputs" / stamp.strftime("%Y%m%d") / CONFIG.stem / stamp.strftime("%Y%m%d%H%M%S")
        command = [str(PYTHON), "-u", "-m", "ego_detection", "run-baseline", "--config", str(CONFIG),
                   "--gpus", "8", "--run-dir", str(run_dir)]
        launch = dict(command=command, run_dir=str(run_dir), launched_at=stamp.isoformat())
        with (QUEUE / "launch.json").open("x") as stream:
            json.dump(launch, stream, indent=2)
        with (QUEUE / "runner.log").open("a") as log:
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            state("running_faster_rcnn", run_dir=str(run_dir), runner_pid=child.pid)
            code = child.wait()
        manifest = json.loads((run_dir / "manifest.json").read_text()) if (run_dir / "manifest.json").exists() else {}
        state("completed" if code == 0 and manifest.get("status") == "completed" else "failed",
              run_dir=str(run_dir), returncode=code, run_status=manifest.get("status"))
        return code


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        state("queue_failed", error=str(error))
        traceback.print_exc()
        sys.exit(1)
