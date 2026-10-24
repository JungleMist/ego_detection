"""Output-local driver extending the existing search with skip thresholds."""
from pathlib import Path
import importlib.util
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
SNAPSHOT = Path(__file__).resolve().parent / "snapshot"
import ego_detection
FUSION_SPEC = importlib.util.spec_from_file_location("ego_detection.ensemble", SNAPSHOT / "ensemble.py")
fusion = importlib.util.module_from_spec(FUSION_SPEC)
sys.modules[FUSION_SPEC.name] = fusion
FUSION_SPEC.loader.exec_module(fusion)
SPEC = importlib.util.spec_from_file_location("ensemble_explorer", SNAPSHOT / "explore_model_ensemble.py")
explorer = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = explorer
SPEC.loader.exec_module(explorer)
explorer.ROOT = ROOT
original_candidates = explorer.candidates


def candidates(config):
    initial = original_candidates(config)
    specs = [row for row in initial if row["method"] == "single"]
    for row in initial:
        if row["method"] == "single":
            continue
        for threshold in config["skip_box_thresholds"]:
            specs.append({**row, "skip_box_thr": threshold,
                          "name": f"{row['name']}_skip{threshold:g}"})
    return specs


explorer.candidates = candidates

if __name__ == "__main__":
    explorer.main()
