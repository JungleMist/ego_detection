"""Build a dependency-free HTML gallery of COCO boxes."""

from __future__ import annotations

import html
import os
import random
from collections import defaultdict
from pathlib import Path

from .data import load_coco


def write_preview(data_root: Path, output: Path, count: int = 24, seed: int = 3407) -> int:
    data_root, output = data_root.resolve(), output.resolve()
    data = load_coco(data_root / "train.json")
    categories = {item["id"]: item["name"] for item in data["categories"]}
    annotations = defaultdict(list)
    for item in data["annotations"]:
        annotations[item["image_id"]].append(item)
    candidates = [image for image in data["images"] if annotations[image["id"]]]
    sample = random.Random(seed).sample(candidates, min(count, len(candidates)))
    output.parent.mkdir(parents=True, exist_ok=True)
    cards = []
    for image in sample:
        image_path = data_root / "images" / image["file_name"]
        relative = html.escape(os.path.relpath(image_path, output.parent), quote=True)
        width, height = image["width"], image["height"]
        boxes = []
        for annotation in annotations[image["id"]]:
            x, y, box_width, box_height = annotation["bbox"]
            label = html.escape(categories[annotation["category_id"]])
            boxes.append(
                f'<rect x="{x}" y="{y}" width="{box_width}" height="{box_height}" />'
                f'<text x="{max(x, 0) + 3}" y="{max(y, 0) + 15}">{label}</text>'
            )
        cards.append(
            f'<article><div class="frame"><img src="{relative}" alt="image {image["id"]}">'
            f'<svg viewBox="0 0 {width} {height}" preserveAspectRatio="none">{"".join(boxes)}</svg></div>'
            f'<p>{image["id"]} · {len(annotations[image["id"]])} boxes</p></article>'
        )
    page = """<!doctype html><html lang="en"><meta charset="utf-8"><title>EgoObjects training preview</title>
<style>body{font:14px system-ui;background:#f5f6f8;color:#202735;margin:24px}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(380px,1fr));gap:20px}article{background:white;padding:12px;border-radius:8px;box-shadow:0 1px 6px #0002}.frame{position:relative}.frame img{display:block;width:100%;height:auto}.frame svg{position:absolute;inset:0;width:100%;height:100%;overflow:hidden}rect{fill:none;stroke:#ff3158;stroke-width:3}text{fill:white;paint-order:stroke;stroke:#202735;stroke-width:4px;font:bold 14px system-ui}p{margin:8px 0 0}</style>
<h1>EgoObjects training preview</h1><p>Seed SEED_PLACEHOLDER; open locally and inspect box alignment and labels.</p><main>""".replace("SEED_PLACEHOLDER", str(seed)) + "".join(cards) + "</main></html>"
    output.write_text(page, encoding="utf-8")
    return len(sample)
