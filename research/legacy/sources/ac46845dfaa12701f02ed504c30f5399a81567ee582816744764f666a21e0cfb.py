"""Conditional paired capture-group bootstrap and plots for frozen fusion."""
from collections import defaultdict
import contextlib
import io
import json
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

DIRECTORY = Path(__file__).resolve().parent
ROOT = DIRECTORY.parents[2]


def evaluate_cache(coco, path):
    with contextlib.redirect_stdout(io.StringIO()):
        evaluator = COCOeval(coco, coco.loadRes(str(path)), "bbox")
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    images, areas = len(evaluator.params.imgIds), len(evaluator.params.areaRng)
    cache = []
    for category in range(len(evaluator.params.catIds)):
        cache.append({image_id: evaluator.evalImgs[category * areas * images + i]
                      for i, image_id in enumerate(evaluator.params.imgIds)})
    return cache, evaluator.stats[0]


def sampled_ap(cache, image_ids):
    values = []
    for category in cache:
        records = [category[i] for i in image_ids if category[i] is not None]
        if not records:
            continue
        positives = sum(np.count_nonzero(record["gtIgnore"] == 0) for record in records)
        if not positives:
            continue
        scores = np.concatenate([record["dtScores"][:100] for record in records])
        order = np.argsort(-scores, kind="mergesort")
        matches = np.concatenate([record["dtMatches"][:, :100] for record in records], axis=1)[:, order]
        ignored = np.concatenate([record["dtIgnore"][:, :100] for record in records], axis=1)[:, order]
        true = np.cumsum((matches != 0) & ~ignored, axis=1).astype(float)
        false = np.cumsum((matches == 0) & ~ignored, axis=1).astype(float)
        recall = true / positives
        precision = true / (true + false + np.spacing(1))
        precision = np.maximum.accumulate(precision[:, ::-1], axis=1)[:, ::-1]
        interpolated = np.zeros((10, 101))
        for threshold in range(10):
            indexes = np.searchsorted(recall[threshold], np.linspace(0, 1, 101), side="left")
            valid = indexes < precision.shape[1]
            interpolated[threshold, valid] = precision[threshold, indexes[valid]]
        values.append(interpolated.mean())
    return float(np.mean(values))


def main():
    summary = json.loads((DIRECTORY / "summary.json").read_text())
    data = json.loads((ROOT / "resource/data/val.json").read_text())
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(ROOT / "resource/data/val.json"))
    rows = [summary["baseline"], summary["proposed"]]
    caches = []
    for row in rows:
        path = DIRECTORY / "candidates" / row["spec"]["name"] / "val.bbox.json"
        cache, ap = evaluate_cache(coco, path)
        reproduced = sampled_ap(cache, sorted(image["id"] for image in data["images"]))
        if abs(reproduced - ap) > 1e-12:
            raise ValueError(f"bootstrap accumulation disagrees with COCOeval: {reproduced} / {ap}")
        caches.append(cache)
    groups = defaultdict(list)
    for image in data["images"]:
        groups[str(image["group_id"])].append(image["id"])
    for value in groups.values():
        value.sort()
    results = {"method": "paired bootstrap of capture groups with replacement; 500 replicates",
               "seed": 20261019, "conditional_on_fixed_models_and_recipe": True,
               "does_not_include_training_or_recipe_selection_uncertainty": True,
               "baseline": rows[0]["spec"]["name"], "fusion": rows[1]["spec"]["name"]}
    for split in ("confirm", "full"):
        selected = sorted(groups) if split == "full" else sorted(summary["partition"][split]["groups"])
        image_ids = sorted(i for group in selected for i in groups[group])
        rng = np.random.default_rng(20261019)
        deltas = []
        for iteration in range(500):
            sampled = rng.choice(selected, size=len(selected), replace=True)
            sampled_ids = [i for group in sampled for i in groups[group]]
            deltas.append(sampled_ap(caches[1], sampled_ids) - sampled_ap(caches[0], sampled_ids))
            if (iteration + 1) % 100 == 0:
                print(f"{split} bootstrap {iteration + 1}/500", flush=True)
        observed = sampled_ap(caches[1], image_ids) - sampled_ap(caches[0], image_ids)
        results[split] = {"delta_AP": observed,
                          "percentile_95_CI": np.quantile(deltas, [.025, .975]).tolist(),
                          "bootstrap_fraction_delta_positive": float(np.mean(np.array(deltas) > 0)),
                          "groups": len(selected), "images": len(image_ids), "deltas": deltas}
    (DIRECTORY / "paired_bootstrap.json").write_text(json.dumps(results, indent=2) + "\n")
    with (DIRECTORY / "analysis.md").open("a") as stream:
        stream.write("\n## 固定方案的配对组 bootstrap\n\n")
        for split in ("confirm", "full"):
            result = results[split]
            lo, hi = result["percentile_95_CI"]
            stream.write(f"- {split}: ΔAP={result['delta_AP']:+.6f}；"
                         f"500 次组重采样的 95% 区间 [{lo:+.6f}, {hi:+.6f}]。\n")
        stream.write("\n该区间仅描述固定预测和固定融合配方下的样本波动，不包含训练种子、"
                     "模型选择或融合搜索的不确定性，也不证明竞赛测试集一定涨分。\n")
    print(json.dumps({k: {x:y for x,y in v.items() if x != 'deltas'} if isinstance(v, dict) else v
                      for k,v in results.items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
