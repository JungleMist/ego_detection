"""Extend the IoU grid using search metrics only and reuse completed candidates."""
from pathlib import Path
import importlib.util
import json
import shutil
import sys

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("wbf_search_driver", HERE / "run_search.py")
driver = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = driver
SPEC.loader.exec_module(driver)
explorer = driver.explorer
original_run = explorer.run_candidate


def run_candidate(spec):
    cached = HERE / "results/candidates" / spec["name"]
    if not (cached / "result.json").is_file():
        return original_run(spec)
    output = explorer.STATE["output"] / "candidates" / spec["name"]
    output.mkdir(parents=True, exist_ok=True)
    for filename in ("fusion.json", "validation.json", "search_metrics.json", "search_metrics.txt", "val.bbox.json"):
        shutil.copy2(cached / filename, output / filename)
    result = json.loads((cached / "result.json").read_text())
    result.pop("confirm", None)
    result.pop("full", None)
    result["reused_from"] = str(cached)
    explorer.write_json(output / "result.json", result)
    return result


explorer.run_candidate = run_candidate

if __name__ == "__main__":
    explorer.main()
