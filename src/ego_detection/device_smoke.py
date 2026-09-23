"""Small data/device training check for CPU, Apple MPS, or CUDA.

This exercises preprocessing, forward/backward, and optimizer steps. It is not
one of the course's detection baselines and does not produce a checkpoint.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from pathlib import Path

from .data import category_mapping, load_coco


def select_device(requested: str):
    import torch

    if requested not in {"auto", "cpu", "mps", "cuda"}:
        raise ValueError(f"unknown device: {requested}")
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this PyTorch environment")
    if requested == "mps" and not torch.backends.mps.is_available():
        built = torch.backends.mps.is_built()
        raise RuntimeError(f"MPS is unavailable (PyTorch built with MPS: {built})")
    return torch.device(requested)


def run_device_smoke(data_root: Path, device_name: str = "auto", steps: int = 3,
                     seed: int = 3407) -> dict:
    if steps < 1:
        raise ValueError("steps must be positive")
    import torch
    from PIL import Image

    device = select_device(device_name)
    data_root = data_root.resolve()
    coco = load_coco(data_root / "train.json")
    to_model, _ = category_mapping(coco["categories"])
    images = {item["id"]: item for item in coco["images"]}
    annotations = defaultdict(list)
    for item in coco["annotations"]:
        x, y, width, height = item["bbox"]
        image = images[item["image_id"]]
        if width > 0 and height > 0 and x >= 0 and y >= 0 and x + width <= image["width"] and y + height <= image["height"]:
            annotations[item["image_id"]].append(item)
    eligible = [images[image_id] for image_id in annotations]
    if not eligible:
        raise ValueError("no training images with valid in-bounds boxes")

    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = torch.nn.Sequential(
        torch.nn.Conv2d(3, 8, kernel_size=3, padding=1),
        torch.nn.ReLU(),
        torch.nn.AdaptiveAvgPool2d(1),
        torch.nn.Flatten(),
        torch.nn.Linear(8, len(to_model) + 4),
    ).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    losses = []
    image_ids = []
    for _ in range(steps):
        image = rng.choice(eligible)
        annotation = annotations[image["id"]][0]
        with Image.open(data_root / "images" / image["file_name"]) as raw:
            resized = raw.convert("RGB").resize((64, 64))
            pixels = torch.tensor(bytearray(resized.tobytes()), dtype=torch.uint8)
        tensor = pixels.reshape(64, 64, 3).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
        label = torch.tensor([to_model[annotation["category_id"]]], dtype=torch.long, device=device)
        x, y, width, height = annotation["bbox"]
        box = torch.tensor([[x / image["width"], y / image["height"],
                             width / image["width"], height / image["height"]]],
                           dtype=torch.float32, device=device)
        optimizer.zero_grad(set_to_none=True)
        output = model(tensor)
        loss = torch.nn.functional.cross_entropy(output[:, :len(to_model)], label)
        loss = loss + torch.nn.functional.smooth_l1_loss(output[:, len(to_model):].sigmoid(), box)
        if not torch.isfinite(loss).item():
            raise RuntimeError("non-finite smoke-test loss")
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
        image_ids.append(image["id"])
    if not all(math.isfinite(value) for value in losses):
        raise RuntimeError("non-finite smoke-test loss")
    return {"device": str(device), "steps": steps, "seed": seed, "image_ids": image_ids,
            "losses": losses, "scope": "data/device smoke only; not a baseline model"}
