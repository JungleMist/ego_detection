#!/usr/bin/env python3
"""Generate the 2026-09-25..29 experiment analysis report from run artifacts."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from datetime import datetime
from html import escape
from pathlib import Path
from statistics import fmean


DATE_DIRS = ("20260925", "20260926", "20260927", "20260928", "20260929")
ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value)


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "未记录"
    rounded = int(round(seconds))
    hours, rest = divmod(rounded, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours} 小时 {minutes:02d} 分"
    if minutes:
        return f"{minutes} 分 {secs:02d} 秒"
    return f"{secs} 秒"


def compact_duration(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    hours = seconds / 3600
    return f"{hours:.2f} h" if hours >= 1 else f"{seconds / 60:.1f} min"


def environment_gpus(path: Path, requested_count: int) -> tuple[str, list[str]]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    visible = []
    for line in lines:
        match = re.match(r"GPU \d+:\s*(.+)", line)
        if match:
            visible.append(match.group(1).strip())
    used = visible[:requested_count] if requested_count else visible
    counts = Counter(used)
    label = " + ".join(
        f"{count}× {name}" if count > 1 else name for name, count in counts.items()
    )
    return label or "未记录", visible


def mmdet_memory_samples(log_text: str) -> list[float]:
    values = []
    for line in log_text.splitlines():
        if "Epoch(train)" not in line:
            continue
        match = re.search(r"\bmemory:\s*([0-9.]+)", line)
        if match:
            values.append(float(match.group(1)) / 1024)
    return values


def yolo_memory_samples(log_text: str) -> list[float]:
    clean = ANSI_RE.sub("", log_text)
    # Keep one terminal (100%) progress record per epoch. The logged value is the
    # representative per-process GPU_mem value reported by Ultralytics.
    pattern = re.compile(
        r"^\s*\d+/\d+\s+([0-9.]+)([GM])\s+.*?100%",
        flags=re.MULTILINE,
    )
    values = []
    for raw, unit in pattern.findall(clean):
        value = float(raw)
        values.append(value if unit == "G" else value / 1024)
    return values


def top_level_block(config_text: str, name: str) -> str:
    match = re.search(
        rf"^{re.escape(name)}\s*=\s*(.*?)(?=^[A-Za-z_]\w*\s*=|\Z)",
        config_text,
        flags=re.MULTILINE | re.DOTALL,
    )
    return match.group(1) if match else ""


def mmdet_optimizer_from_config(config_text: str) -> tuple[str, str, str]:
    block = top_level_block(config_text, "optim_wrapper")
    name_match = re.search(r"type='(AdamW|SGD)'", block)
    lr_match = re.search(r"\blr=([0-9.eE+-]+)", block)
    extras = []
    momentum_match = re.search(r"\bmomentum=([0-9.eE+-]+)", block)
    betas_match = re.search(r"\bbetas=\(\s*([0-9.eE+-]+),\s*([0-9.eE+-]+)", block)
    decay_match = re.search(r"\bweight_decay=([0-9.eE+-]+)", block)
    if momentum_match:
        extras.append(f"momentum={momentum_match.group(1)}")
    if betas_match:
        extras.append(f"betas=[{betas_match.group(1)}, {betas_match.group(2)}]")
    if decay_match:
        extras.append(f"weight decay={decay_match.group(1)}")
    return (
        name_match.group(1) if name_match else "未记录",
        lr_match.group(1) if lr_match else "未记录",
        "；".join(extras),
    )


def mmdet_scheduler_from_config(config_text: str) -> str:
    block = top_level_block(config_text, "param_scheduler")
    parts = []
    entries = re.findall(r"dict\((.*?)\)(?=,\s*(?:dict|\]))", block, flags=re.DOTALL)
    for raw in entries:
        if "type='LinearLR'" in raw:
            end = re.search(r"\bend=(\d+)", raw)
            parts.append(f"Linear warmup {end.group(1) if end else '—'} iter")
        elif "type='MultiStepLR'" in raw:
            milestones_match = re.search(r"\bmilestones=\[(.*?)\]", raw, flags=re.DOTALL)
            milestones = [int(value) for value in re.findall(r"\d+", milestones_match.group(1))] if milestones_match else []
            gamma = re.search(r"\bgamma=([0-9.eE+-]+)", raw)
            end = re.search(r"\bend=(\d+)", raw)
            parts.append(
                f"MultiStep milestones={milestones}, γ={gamma.group(1) if gamma else '—'}，"
                f"end={end.group(1) if end else '—'}"
            )
    return "；".join(parts) or "未记录"


def infer_mmdet_config(config_text: str) -> dict:
    model_match = re.search(r"type='(FasterRCNN|DeformableDETR)'", config_text)
    depth_match = re.search(r"\bdepth=(\d+)", config_text)
    auto_match = re.search(r"auto_scale_lr\s*=\s*dict\(([^\n]+)\)", config_text)
    auto_raw = auto_match.group(1) if auto_match else "未记录"
    enabled = bool(re.search(r"enable=True", auto_raw))
    base_match = re.search(r"base_batch_size=(\d+)", auto_raw)
    model_type = model_match.group(1) if model_match else "MMDetection detector"
    depth = int(depth_match.group(1)) if depth_match else None
    train_cfg = top_level_block(config_text, "train_cfg")
    train_dataloader = top_level_block(config_text, "train_dataloader")
    epochs_match = re.search(r"\bmax_epochs=(\d+)", train_cfg)
    batch_match = re.search(r"\bbatch_size=(\d+)", train_dataloader)
    model_label = (
        model_type.replace("DeformableDETR", "Deformable DETR")
        .replace("FasterRCNN", "Faster R-CNN")
    )
    if depth:
        model_label += f" · ResNet-{depth}"
    return {
        "family": "Deformable DETR" if "DeformableDETR" in model_type else "Faster R-CNN",
        "model_label": model_label,
        "epochs": int(epochs_match.group(1)) if epochs_match else None,
        "per_gpu_batch": int(batch_match.group(1)) if batch_match else None,
        "auto_scale_enabled": enabled,
        "auto_scale_base": int(base_match.group(1)) if base_match else None,
        "auto_scale_text": (
            f"开启，基准 batch={base_match.group(1) if base_match else '未记录'}"
            if enabled
            else f"关闭（{auto_raw}）"
        ),
    }


def infer_yolo_config(config_text: str) -> dict:
    model_match = re.search(r"^model:\s*(\S+)", config_text, flags=re.MULTILINE)
    epoch_match = re.search(r"^\s+epochs:\s*(\d+)", config_text, flags=re.MULTILINE)
    image_match = re.search(r"^\s+imgsz:\s*(\d+)", config_text, flags=re.MULTILINE)
    warmup_match = re.search(r"^\s+warmup_epochs:\s*([0-9.]+)", config_text, flags=re.MULTILINE)
    batch_match = re.search(r"^per_gpu_batch_size:\s*(\d+)", config_text, flags=re.MULTILINE)
    model = model_match.group(1) if model_match else "YOLO26"
    suffix = model.replace(".pt", "").replace("yolo26", "").upper()
    return {
        "family": "YOLO26",
        "model_label": f"YOLO26{suffix}",
        "epochs": int(epoch_match.group(1)) if epoch_match else None,
        "per_gpu_batch": int(batch_match.group(1)) if batch_match else None,
        "image_size": int(image_match.group(1)) if image_match else None,
        "warmup_epochs": float(warmup_match.group(1)) if warmup_match else None,
        "auto_scale_enabled": False,
        "auto_scale_base": None,
        "auto_scale_text": "不适用（Ultralytics optimizer=auto）",
    }


def optimizer_details(parameters: dict, training_summary: dict | None) -> tuple[str, str, str]:
    optimizer = parameters.get("optimizer")
    if optimizer:
        name = optimizer.get("type", "未记录")
        lr = optimizer.get("lr")
        extras = []
        if "momentum" in optimizer:
            extras.append(f"momentum={optimizer['momentum']}")
        if "betas" in optimizer:
            extras.append(f"betas={optimizer['betas']}")
        if "weight_decay" in optimizer:
            extras.append(f"weight decay={optimizer['weight_decay']}")
        return name, f"{lr:.6g}" if isinstance(lr, (int, float)) else "未记录", "；".join(extras)

    configured = parameters.get("train", {}).get("optimizer", "未记录")
    resolved = ""
    if training_summary:
        lines = training_summary.get("optimizer_log", [])
        for line in lines:
            match = re.search(r"optimizer:\s*([A-Za-z]+)\(lr=([0-9.]+)", line)
            if match:
                decays = sorted({float(value) for value in re.findall(r"decay=([0-9.]+)", line)})
                decay_text = "/".join(f"{value:g}" for value in decays) or "未记录"
                resolved = f"{match.group(1)}；parameter-group weight decay={decay_text}"
                return resolved.split("；")[0], match.group(2), "；".join(resolved.split("；")[1:])
    return str(configured), "自动", "由 Ultralytics 在训练时解析"


def history_time(manifest: dict, status: str) -> str | None:
    for item in manifest.get("history", []):
        if item.get("status") == status:
            return item.get("at", {}).get("local")
    return None


def size_ap_metrics(path: Path) -> dict[str, float | None]:
    values: dict[str, float | None] = {"small": None, "medium": None, "large": None}
    if not path.exists():
        return values
    text = path.read_text(encoding="utf-8", errors="replace")
    pattern = re.compile(
        r"Average Precision\s+\(AP\).*?IoU=0\.50:0\.95\s*\|\s*"
        r"area=\s*(small|medium|large)\s*\|\s*maxDets=100\s*\]\s*=\s*(-?[0-9.]+)"
    )
    for area, raw in pattern.findall(text):
        values[area] = float(raw)
    return values


def training_recipe(config_text: str, parameters: dict, is_yolo: bool) -> tuple[str, str, str]:
    preprocessing = parameters.get("dataset_preprocessing")
    if preprocessing:
        preprocessing_text = (
            f"离线 {preprocessing.get('method', '已记录')} 预处理；"
            f"短边至少 {preprocessing.get('min_short_side', '—')}，"
            f"最大放大 {preprocessing.get('max_upscale', '—')}×"
        )
    else:
        preprocessing_text = "未记录离线图像预处理元数据"

    if is_yolo:
        amp_match = re.search(r"^\s+amp:\s*(true|false)", config_text, flags=re.MULTILINE | re.IGNORECASE)
        image_match = re.search(r"^\s+imgsz:\s*(\d+)", config_text, flags=re.MULTILINE)
        close_match = re.search(r"^\s+close_mosaic:\s*(\d+)", config_text, flags=re.MULTILINE)
        precision = "AMP" if amp_match and amp_match.group(1).lower() == "true" else "FP32"
        image_size = image_match.group(1) if image_match else "—"
        augmentation = (
            f"{image_size}×{image_size}；Ultralytics 增强；"
            f"最后 {close_match.group(1) if close_match else '—'} epochs 关闭 Mosaic"
        )
    else:
        precision = "AMP" if "type='AmpOptimWrapper'" in config_text else "FP32"
        if "type='CachedMosaic'" in config_text:
            augmentation = "CachedMosaic + affine/HSV/flip；模型输入约 640×640"
        elif "type='RandomCrop'" in config_text and "type='RandomChoiceResize'" in config_text:
            augmentation = "多尺度 RandomChoiceResize + RandomCrop + flip"
        elif "type='RandomChoiceResize'" in config_text:
            augmentation = "多尺度 RandomChoiceResize + flip"
        else:
            augmentation = "Resize + flip（详见解析后配置快照）"
    return precision, augmentation, preprocessing_text


def collect_run(run_dir: Path, root: Path) -> dict:
    manifest = read_json(run_dir / "manifest.json")
    parameters = read_json(run_dir / "parameters.json")
    stage = manifest.get("stage")
    is_yolo = stage == "yolo26"
    config_name = "config.yaml" if is_yolo else "config.py"
    config_path = run_dir / config_name
    config_text = config_path.read_text(encoding="utf-8", errors="replace")
    config = infer_yolo_config(config_text) if is_yolo else infer_mmdet_config(config_text)
    missing_config_fields = [key for key in ("family", "model_label", "epochs", "per_gpu_batch") if config.get(key) is None]
    if missing_config_fields:
        raise ValueError(f"{config_path}: missing required fields parsed from output config: {missing_config_fields}")

    train_start = history_time(manifest, "training")
    train_end = history_time(manifest, "trained")
    training_seconds = None
    if train_start and train_end:
        training_seconds = (parse_time(train_end) - parse_time(train_start)).total_seconds()

    metrics_path = run_dir / "logs" / "metrics.json"
    metrics = read_json(metrics_path) if metrics_path.exists() else {}
    size_ap = size_ap_metrics(run_dir / "evaluation" / "val_metrics.txt")
    training_summary_path = run_dir / "training_summary.json"
    training_summary = read_json(training_summary_path) if training_summary_path.exists() else None
    if is_yolo:
        optimizer, configured_lr, optimizer_extra = optimizer_details(parameters, training_summary)
        scheduler = f"Ultralytics 默认调度；warmup {config.get('warmup_epochs', '—'):g} epochs"
    else:
        optimizer, configured_lr, optimizer_extra = mmdet_optimizer_from_config(config_text)
        scheduler = mmdet_scheduler_from_config(config_text)
    precision, augmentation, preprocessing = training_recipe(config_text, parameters, is_yolo)

    log_path = run_dir / "logs" / "train.log"
    log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    memory_samples = yolo_memory_samples(log_text) if is_yolo else mmdet_memory_samples(log_text)
    memory_mean = fmean(memory_samples) if memory_samples else None
    memory_min = min(memory_samples) if memory_samples else None
    memory_max = max(memory_samples) if memory_samples else None

    gpu_count = int(manifest.get("gpu_count", parameters.get("gpu_count", 0)))
    gpu_label, visible_gpus = environment_gpus(run_dir / "environment.txt", gpu_count)
    run_time = manifest.get("started_at", {}).get("local", "")
    short_id = manifest.get("experiment_id", run_dir.name)
    per_gpu_batch = config.get("per_gpu_batch")
    global_batch = per_gpu_batch * gpu_count if per_gpu_batch is not None else None
    parameter_epochs = parameters.get("train", {}).get("epochs") if is_yolo else parameters.get("max_epochs")
    if parameter_epochs != config.get("epochs"):
        raise ValueError(
            f"{config_path}: config epochs={config.get('epochs')} disagrees with parameters.json epochs={parameter_epochs}"
        )
    if parameters.get("per_gpu_batch_size") != per_gpu_batch:
        raise ValueError(
            f"{config_path}: config batch={per_gpu_batch} disagrees with parameters.json batch={parameters.get('per_gpu_batch_size')}"
        )
    if parameters.get("global_batch_size") != global_batch:
        raise ValueError(
            f"{config_path}: config-derived global batch={global_batch} disagrees with parameters.json global batch={parameters.get('global_batch_size')}"
        )
    if not is_yolo:
        parameter_optimizer = parameters.get("optimizer", {})
        if parameter_optimizer.get("type") != optimizer:
            raise ValueError(
                f"{config_path}: config optimizer={optimizer} disagrees with parameters.json optimizer={parameter_optimizer.get('type')}"
            )
        parameter_lr = parameter_optimizer.get("lr")
        if parameter_lr is None or not math.isclose(float(configured_lr), float(parameter_lr), rel_tol=0, abs_tol=1e-12):
            raise ValueError(
                f"{config_path}: config lr={configured_lr} disagrees with parameters.json lr={parameter_lr}"
            )
    effective_lr = configured_lr
    lr_note = "训练时解析值" if is_yolo else "配置值（未自动缩放）"
    if not is_yolo and config.get("auto_scale_enabled") and config.get("auto_scale_base"):
        scaled = float(configured_lr) * global_batch / config["auto_scale_base"]
        effective_lr = f"{scaled:.6g}"
        lr_note = f"由配置值 {configured_lr} 按全局 batch {global_batch}/{config['auto_scale_base']} 缩放"

    top_classes = sorted(metrics.get("per_class", {}).items(), key=lambda item: item[1], reverse=True)
    relative_dir = run_dir.relative_to(root).as_posix()
    evidence = [
        f"{relative_dir}/{config_name}",
        f"{relative_dir}/parameters.json",
        f"{relative_dir}/manifest.json",
        f"{relative_dir}/environment.txt",
        f"{relative_dir}/logs/train.log",
        f"{relative_dir}/logs/metrics.json",
        f"{relative_dir}/evaluation/val_metrics.txt",
    ]

    return {
        "id": short_id,
        "date": run_time[:10],
        "time": run_time[11:16],
        "started_at": run_time,
        "status": manifest.get("status", "unknown"),
        "stage": stage,
        "family": config["family"],
        "model": config["model_label"],
        "pipeline": manifest.get("pipeline", ""),
        "gpu_count": gpu_count,
        "gpu": gpu_label,
        "visible_gpu_count": len(visible_gpus),
        "training_seconds": training_seconds,
        "duration": format_duration(training_seconds),
        "duration_compact": compact_duration(training_seconds),
        "training_hours": training_seconds / 3600 if training_seconds is not None else None,
        "memory_gib": memory_mean,
        "memory_min_gib": memory_min,
        "memory_max_gib": memory_max,
        "memory_samples": len(memory_samples),
        "memory_method": "每 epoch 末 GPU_mem" if is_yolo else "Epoch(train) 日志 memory",
        "epochs": config.get("epochs"),
        "per_gpu_batch": per_gpu_batch,
        "global_batch": global_batch,
        "optimizer": optimizer,
        "lr": effective_lr,
        "configured_lr": configured_lr,
        "lr_note": lr_note,
        "optimizer_extra": optimizer_extra,
        "precision": precision,
        "augmentation": augmentation,
        "preprocessing": preprocessing,
        "scheduler": scheduler,
        "auto_scale": config.get("auto_scale_text"),
        "auto_scale_enabled": config.get("auto_scale_enabled"),
        "auto_scale_base": config.get("auto_scale_base"),
        "image_size": config.get("image_size"),
        "map": metrics.get("bbox_mAP_50_95"),
        "ap50": metrics.get("bbox_AP50"),
        "ap75": metrics.get("bbox_AP75"),
        "ap_s": size_ap["small"],
        "ap_m": size_ap["medium"],
        "ap_l": size_ap["large"],
        "top_classes": top_classes[:3],
        "bottom_classes": list(reversed(top_classes[-3:])),
        "config_file": f"{relative_dir}/{config_name}",
        "run_dir": relative_dir,
        "evidence": evidence,
        "weights_ignored": True,
    }


def metric(value: float | None) -> str:
    return "—" if value is None else f"{value:.3f}"


def memory(value: float | None) -> str:
    return "未记录" if value is None else f"{value:.1f} GiB"


def bar_rows(runs: list[dict]) -> str:
    ranked = sorted(runs, key=lambda run: run["map"] if run["map"] is not None else -1, reverse=True)
    rows = []
    for index, run in enumerate(ranked):
        width = max(0, (run["map"] or 0) * 100)
        rows.append(
            f"""
            <div class="rank-row" data-family="{escape(run['family'])}">
              <span class="rank-number">{index + 1:02d}</span>
              <span class="rank-label"><strong>{escape(run['model'])}</strong><small>{escape(run['id'])} · {escape(run['gpu'])}</small></span>
              <span class="rank-track"><i style="width:{width:.1f}%"></i></span>
              <span class="rank-value">{metric(run['map'])}</span>
            </div>"""
        )
    return "".join(rows)


def size_ap_rows(runs: list[dict]) -> str:
    rows = []
    for run in sorted(runs, key=lambda item: item["map"] if item["map"] is not None else -1, reverse=True):
        cells = []
        for key, label in (("ap_s", "S"), ("ap_m", "M"), ("ap_l", "L")):
            value = run[key]
            width = max(0, (value or 0) * 100)
            cells.append(
                f'<div class="size-cell size-{label.lower()}"><span class="size-track">'
                f'<i style="width:{width:.1f}%"></i></span><b>{metric(value)}</b></div>'
            )
        rows.append(
            f'<div class="size-row"><div class="size-name"><strong>{escape(run["model"])}</strong>'
            f'<small>{escape(run["id"])} · {escape(run["gpu"])}</small></div>{"".join(cells)}</div>'
        )
    return "".join(rows)


def table_rows(runs: list[dict]) -> str:
    rows = []
    for run in sorted(runs, key=lambda item: item["started_at"]):
        family_slug = run["family"].lower().replace(" ", "-")
        config_bits = [
            f"{run['epochs']} epochs",
            f"batch {run['per_gpu_batch']}×{run['gpu_count']}={run['global_batch']}",
            f"{run['optimizer']} · 有效/解析 lr {run['lr']}",
            f"{run['precision']} · {run['augmentation']}",
            run["preprocessing"],
        ]
        if run.get("image_size"):
            config_bits.append(f"img {run['image_size']}")
        rows.append(
            f"""
            <tr data-family="{family_slug}" data-gpu="{'a800' if 'A800' in run['gpu'] else '3090'}">
              <td class="mono nowrap">{escape(run['date'][5:])}<br><span class="muted">{escape(run['time'])}</span></td>
              <td><span class="family-dot {family_slug}"></span><strong>{escape(run['model'])}</strong><br><span class="mono muted">{escape(run['id'])}</span></td>
              <td>{escape(run['gpu'])}<br><span class="muted">训练使用 {run['gpu_count']} 卡</span></td>
              <td class="numeric">{memory(run['memory_gib'])}<br><span class="muted">n={run['memory_samples']}</span></td>
              <td class="numeric">{escape(run['duration_compact'])}</td>
              <td>{'<br>'.join(escape(bit) for bit in config_bits)}</td>
              <td class="numeric metric-main">{metric(run['map'])}<br><span class="muted">{metric(run['ap50'])} / {metric(run['ap75'])}</span></td>
              <td class="numeric">{metric(run['ap_s'])} / {metric(run['ap_m'])} / {metric(run['ap_l'])}</td>
              <td><button class="detail-button" type="button" data-dialog="dialog-{escape(run['id'])}" aria-label="查看 {escape(run['id'])} 的配置证据">查看证据</button></td>
            </tr>"""
        )
    return "".join(rows)


def run_dialogs(runs: list[dict]) -> str:
    dialogs = []
    for run in runs:
        class_text = "；".join(f"{name} {value:.3f}" for name, value in run["top_classes"]) or "未记录"
        low_text = "；".join(f"{name} {value:.3f}" for name, value in run["bottom_classes"]) or "未记录"
        evidence = "".join(f"<li><code>{escape(path)}</code></li>" for path in run["evidence"])
        memory_range = (
            f"{run['memory_min_gib']:.1f}–{run['memory_max_gib']:.1f} GiB"
            if run["memory_min_gib"] is not None
            else "未记录"
        )
        visible_note = ""
        if run["visible_gpu_count"] and run["visible_gpu_count"] != run["gpu_count"]:
            visible_note = (
                f"<p class='callout compact'>环境文件列出 {run['visible_gpu_count']} 张可见 GPU；"
                f"manifest 与训练命令明确使用 {run['gpu_count']} 张，因此报告按实际训练进程数计数。</p>"
            )
        dialogs.append(
            f"""
            <dialog id="dialog-{escape(run['id'])}">
              <form method="dialog"><button class="dialog-close" aria-label="关闭">×</button></form>
              <p class="eyebrow">实验 {escape(run['id'])}</p>
              <h2>{escape(run['model'])}</h2>
              {visible_note}
              <div class="detail-grid">
                <div><span>GPU</span><strong>{escape(run['gpu'])} · {run['gpu_count']} 卡</strong></div>
                <div><span>训练耗时</span><strong>{escape(run['duration'])}</strong></div>
                <div><span>平均显存</span><strong>{memory(run['memory_gib'])}</strong><small>{escape(run['memory_method'])}，{run['memory_samples']} 个样本，范围 {memory_range}</small></div>
                <div><span>验证指标</span><strong>mAP {metric(run['map'])}</strong><small>AP50 {metric(run['ap50'])} · AP75 {metric(run['ap75'])}</small></div>
                <div><span>尺寸 AP</span><strong>S {metric(run['ap_s'])} · M {metric(run['ap_m'])} · L {metric(run['ap_l'])}</strong><small>IoU 0.50:0.95，maxDets=100</small></div>
                <div><span>Batch</span><strong>{run['per_gpu_batch']} / 卡 · 全局 {run['global_batch']}</strong></div>
                <div><span>训练周期</span><strong>{run['epochs']} epochs</strong></div>
              </div>
              <h3>实际配置摘要</h3>
              <dl class="config-list">
                <dt>优化器</dt><dd>{escape(run['optimizer'])}，有效/解析 lr={escape(str(run['lr']))}{'；' + escape(run['optimizer_extra']) if run['optimizer_extra'] else ''}<br><small>{escape(run['lr_note'])}</small></dd>
                <dt>学习率缩放</dt><dd>{escape(run['auto_scale'])}</dd>
                <dt>调度器</dt><dd>{escape(run['scheduler'])}</dd>
                <dt>数值精度</dt><dd>{escape(run['precision'])}</dd>
                <dt>训练输入与增强</dt><dd>{escape(run['augmentation'])}</dd>
                <dt>离线预处理</dt><dd>{escape(run['preprocessing'])}</dd>
                <dt>配置快照</dt><dd><code>{escape(run['config_file'])}</code></dd>
                <dt>高 AP 类别</dt><dd>{escape(class_text)}</dd>
                <dt>低 AP 类别</dt><dd>{escape(low_text)}</dd>
              </dl>
              <h3>证据文件</h3>
              <ul class="evidence-list">{evidence}</ul>
              <p class="footnote">权重文件不参与本报告的完整性判断；完成状态来自 manifest 的状态轨迹和指标产物。</p>
            </dialog>"""
        )
    return "".join(dialogs)


def build_html(runs: list[dict]) -> str:
    best = max(runs, key=lambda run: run["map"] if run["map"] is not None else -1)
    total_training_seconds = sum(run["training_seconds"] or 0 for run in runs)
    families = Counter(run["family"] for run in runs)
    gpus = Counter("A800" if "A800" in run["gpu"] else "RTX 3090" for run in runs)
    data_json = json.dumps(runs, ensure_ascii=False).replace("</", "<\/")
    family_summary = " · ".join(f"{name} {count}" for name, count in families.items())
    gpu_summary = " · ".join(f"{name} {count}" for name, count in gpus.items())
    rcnn = [run for run in runs if run["family"] == "Faster R-CNN"]
    detr = [run for run in runs if run["family"] == "Deformable DETR"]
    yolo = [run for run in runs if run["family"] == "YOLO26"]
    rcnn_best = max(rcnn, key=lambda run: run["map"])
    detr_best = max(detr, key=lambda run: run["map"])
    yolo_best = max(yolo, key=lambda run: run["map"])
    size_best = {
        key: max(runs, key=lambda run: run[key] if run[key] is not None else -1)
        for key in ("ap_s", "ap_m", "ap_l")
    }
    size_means = {
        key: fmean(run[key] for run in runs if run[key] is not None)
        for key in ("ap_s", "ap_m", "ap_l")
    }
    large_lead_count = sum(
        run["ap_l"] is not None
        and run["ap_l"] >= max(run["ap_s"] or -math.inf, run["ap_m"] or -math.inf)
        for run in runs
    )
    starts_by_day = Counter(run["date"] for run in runs)
    day_items = "".join(
        f'<div><strong>{day[5:]}</strong><span>{starts_by_day.get(day, 0)} 次启动</span></div>'
        for day in ("2026-09-25", "2026-09-26", "2026-09-27", "2026-09-28", "2026-09-29")
    )

    html = r'''<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="light">
  <title>EgoObjects 实验可视化分析 · 2026-09-25—29</title>
  <style>
    :root {
      --canvas: #edf3f5; --surface: #ffffff; --ink: #10252d; --muted: #60737a;
      --rule: #cbd8dc; --navy: #0c2f3b; --cyan: #00a7a5; --cyan-dark: #087b7b;
      --blue: #376bd6; --coral: #db5b4b; --amber: #d49a18; --focus: #005fcc;
      --shadow: 0 16px 40px rgba(12, 47, 59, .10); --radius: 14px;
      --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, "Liberation Mono", monospace;
      --sans: Inter, "Noto Sans SC", "PingFang SC", "Microsoft YaHei", system-ui, sans-serif;
    }
    * { box-sizing: border-box; }
    html { scroll-behavior: smooth; }
    body { margin: 0; color: var(--ink); background: var(--canvas); font: 15px/1.65 var(--sans); }
    a { color: var(--cyan-dark); }
    button { font: inherit; }
    button:focus-visible, a:focus-visible { outline: 3px solid var(--focus); outline-offset: 3px; }
    .wrap { width: min(1440px, calc(100% - 40px)); margin-inline: auto; }
    .hero { color: white; background: var(--navy); padding: 34px 0 42px; border-bottom: 6px solid var(--cyan); }
    .hero-grid { display: grid; grid-template-columns: minmax(0, 1.6fr) minmax(280px, .7fr); gap: 48px; align-items: end; }
    .eyebrow { margin: 0 0 8px; color: #76ded7; font: 700 12px/1.2 var(--mono); letter-spacing: .12em; text-transform: uppercase; }
    h1 { max-width: 900px; margin: 0; font-size: clamp(34px, 5vw, 70px); line-height: 1.02; letter-spacing: -.045em; }
    .hero p { max-width: 820px; margin: 20px 0 0; color: #cae0e5; font-size: 17px; }
    .hero-stamp { border-left: 1px solid #46636c; padding-left: 24px; }
    .hero-stamp strong { display: block; font: 700 clamp(38px, 6vw, 76px)/1 var(--mono); color: #fff; }
    .hero-stamp span { color: #9ebac2; }
    .evidence-band { background: #d8e8eb; border-bottom: 1px solid #b8ccd1; }
    .evidence-band .wrap { display: grid; grid-template-columns: 180px 1fr; gap: 22px; padding-block: 18px; }
    .evidence-band strong { font: 700 12px/1.5 var(--mono); letter-spacing: .08em; text-transform: uppercase; }
    .evidence-band p { margin: 0; }
    main { padding: 34px 0 72px; }
    section { margin-top: 48px; scroll-margin-top: 20px; }
    .section-head { display: grid; grid-template-columns: minmax(0, 1fr) minmax(220px, 420px); gap: 32px; align-items: end; margin-bottom: 20px; border-bottom: 2px solid var(--navy); padding-bottom: 13px; }
    .section-head h2 { margin: 0; font-size: clamp(26px, 3.4vw, 42px); line-height: 1.1; letter-spacing: -.025em; }
    .section-head p { margin: 0; color: var(--muted); }
    .summary-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 1px; background: var(--rule); border: 1px solid var(--rule); }
    .summary { min-height: 154px; padding: 22px; background: var(--surface); }
    .summary span { display: block; color: var(--muted); font: 700 12px/1.3 var(--mono); text-transform: uppercase; letter-spacing: .08em; }
    .summary strong { display: block; margin: 15px 0 7px; font: 750 clamp(27px, 3vw, 43px)/1 var(--mono); letter-spacing: -.04em; }
    .summary small { display: block; color: var(--muted); }
    .day-strip { display: grid; grid-template-columns: repeat(5, 1fr); margin-top: 16px; border: 1px solid var(--rule); background: var(--rule); gap: 1px; }
    .day-strip div { display: flex; align-items: baseline; justify-content: space-between; gap: 10px; padding: 12px 16px; background: var(--surface); }
    .day-strip strong { font: 700 14px var(--mono); }
    .day-strip span { color: var(--muted); font-size: 12px; }
    .analysis-grid { display: grid; grid-template-columns: minmax(0, 1.35fr) minmax(340px, .65fr); gap: 22px; }
    .panel { background: var(--surface); border: 1px solid var(--rule); padding: clamp(18px, 2.5vw, 30px); box-shadow: var(--shadow); }
    .panel h3 { margin: 0 0 5px; font-size: 21px; }
    .panel-lede { margin: 0 0 22px; color: var(--muted); }
    .rank-chart { display: grid; gap: 8px; }
    .rank-row { display: grid; grid-template-columns: 30px minmax(180px, 1.1fr) minmax(120px, 1fr) 46px; gap: 12px; align-items: center; min-height: 38px; }
    .rank-number { color: #7d9096; font: 12px var(--mono); }
    .rank-label { line-height: 1.2; overflow: hidden; }
    .rank-label strong, .rank-label small { display: block; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .rank-label small { color: var(--muted); margin-top: 3px; font: 11px var(--mono); }
    .rank-track { height: 12px; background: #e2eaec; overflow: hidden; }
    .rank-track i { display: block; height: 100%; background: var(--cyan); }
    .rank-row[data-family="Faster R-CNN"] .rank-track i { background: var(--blue); }
    .rank-row[data-family="Deformable DETR"] .rank-track i { background: var(--coral); }
    .rank-value { text-align: right; font: 700 13px var(--mono); }
    .findings { display: grid; gap: 1px; background: var(--rule); border: 1px solid var(--rule); }
    .finding { background: #f9fbfb; padding: 20px; }
    .finding b { display: block; margin-bottom: 5px; font-size: 17px; }
    .finding p { margin: 0; color: #405860; }
    .finding.alert { border-left: 5px solid var(--coral); }
    .scatter-wrap { overflow-x: auto; }
    #scatter { display: block; width: 100%; min-width: 620px; height: auto; background: #f9fbfb; border: 1px solid var(--rule); }
    .legend { display: flex; flex-wrap: wrap; gap: 16px; margin-top: 12px; color: var(--muted); font-size: 13px; }
    .legend i, .family-dot { display: inline-block; width: 10px; height: 10px; margin-right: 6px; border-radius: 50%; background: var(--cyan); }
    .legend .rcnn, .family-dot.faster-r-cnn { background: var(--blue); }
    .legend .detr, .family-dot.deformable-detr { background: var(--coral); }
    .size-chart { display: grid; gap: 1px; background: var(--rule); border: 1px solid var(--rule); }
    .size-head, .size-row { display: grid; grid-template-columns: minmax(250px, 1.25fr) repeat(3, minmax(145px, 1fr)); gap: 1px; background: var(--rule); }
    .size-head > *, .size-row > * { background: var(--surface); padding: 10px 12px; }
    .size-head { color: var(--muted); font: 700 11px/1.3 var(--mono); letter-spacing: .04em; text-transform: uppercase; }
    .size-name strong, .size-name small { display: block; }
    .size-name small { color: var(--muted); font: 11px/1.4 var(--mono); }
    .size-cell { display: grid; grid-template-columns: 1fr 42px; gap: 9px; align-items: center; }
    .size-cell b { text-align: right; font: 700 12px var(--mono); }
    .size-track { display: block; height: 9px; background: #e2eaec; }
    .size-track i { display: block; height: 100%; background: var(--amber); }
    .size-m .size-track i { background: var(--blue); }
    .size-l .size-track i { background: var(--cyan); }
    .controls { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }
    .filter { border: 1px solid #93a8ae; background: var(--surface); color: var(--ink); padding: 8px 13px; min-height: 42px; cursor: pointer; }
    .filter[aria-pressed="true"] { color: white; background: var(--navy); border-color: var(--navy); }
    .table-shell { overflow-x: auto; background: var(--surface); border: 1px solid var(--rule); }
    table { width: 100%; min-width: 1180px; border-collapse: collapse; }
    th { position: sticky; top: 0; z-index: 1; padding: 12px; color: #d6e6e9; background: var(--navy); text-align: left; font: 700 11px/1.3 var(--mono); letter-spacing: .04em; text-transform: uppercase; }
    td { padding: 14px 12px; border-bottom: 1px solid #dbe4e6; vertical-align: top; }
    tbody tr:hover { background: #f0f7f7; }
    tbody tr:last-child td { border-bottom: 0; }
    .numeric { text-align: right; font-family: var(--mono); }
    .metric-main { font-weight: 750; color: var(--cyan-dark); }
    .muted { color: var(--muted); font-size: 12px; }
    .mono { font-family: var(--mono); }
    .nowrap { white-space: nowrap; }
    .detail-button { border: 1px solid var(--cyan-dark); color: var(--cyan-dark); background: white; padding: 7px 10px; cursor: pointer; white-space: nowrap; }
    .method-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 20px; }
    .method { padding-top: 14px; border-top: 4px solid var(--navy); }
    .method h3 { margin: 0 0 7px; }
    .method p { margin: 0; color: var(--muted); }
    .callout { padding: 16px 18px; background: #fff7df; border-left: 5px solid var(--amber); }
    .callout.compact { margin: 14px 0; font-size: 13px; }
    dialog { width: min(900px, calc(100% - 28px)); max-height: 88vh; border: 0; border-top: 7px solid var(--cyan); padding: clamp(22px, 4vw, 42px); color: var(--ink); box-shadow: 0 30px 90px rgba(0,0,0,.35); }
    dialog::backdrop { background: rgba(3, 24, 31, .74); }
    dialog h2 { margin: 0 45px 22px 0; font-size: clamp(27px, 4vw, 42px); }
    dialog h3 { margin: 28px 0 10px; }
    .dialog-close { position: absolute; right: 18px; top: 16px; width: 44px; height: 44px; border: 1px solid var(--rule); background: white; font-size: 28px; cursor: pointer; }
    .detail-grid { display: grid; grid-template-columns: repeat(3, 1fr); border: 1px solid var(--rule); }
    .detail-grid div { min-height: 105px; padding: 15px; border: solid var(--rule); border-width: 0 1px 1px 0; }
    .detail-grid span, .detail-grid small { display: block; color: var(--muted); font-size: 12px; }
    .detail-grid strong { display: block; margin: 7px 0; }
    .config-list { display: grid; grid-template-columns: 150px 1fr; margin: 0; border-top: 1px solid var(--rule); }
    .config-list dt, .config-list dd { margin: 0; padding: 10px 0; border-bottom: 1px solid var(--rule); }
    .config-list dt { color: var(--muted); }
    code { overflow-wrap: anywhere; font: 12px/1.5 var(--mono); }
    .evidence-list { padding-left: 20px; }
    .footnote { color: var(--muted); font-size: 12px; }
    footer { color: #bad0d5; background: var(--navy); padding: 28px 0; }
    footer p { margin: 0; }
    .hidden { display: none; }
    @media (max-width: 960px) {
      .hero-grid, .section-head, .analysis-grid { grid-template-columns: 1fr; }
      .hero-stamp { border-left: 0; border-top: 1px solid #46636c; padding: 20px 0 0; }
      .summary-grid { grid-template-columns: repeat(2, 1fr); }
      .day-strip { grid-template-columns: repeat(3, 1fr); }
      .method-grid { grid-template-columns: 1fr; }
      .detail-grid { grid-template-columns: repeat(2, 1fr); }
      .size-chart { overflow-x: auto; }
      .size-head, .size-row { min-width: 840px; }
    }
    @media (max-width: 620px) {
      .wrap { width: min(100% - 24px, 1440px); }
      .hero { padding-top: 25px; }
      .evidence-band .wrap { grid-template-columns: 1fr; gap: 4px; }
      .summary-grid { grid-template-columns: 1fr; }
      .day-strip { grid-template-columns: 1fr; }
      .summary { min-height: 125px; }
      .rank-row { grid-template-columns: 22px minmax(130px, 1fr) 42px; gap: 8px; }
      .rank-track { grid-column: 2 / 4; grid-row: 2; }
      .detail-grid { grid-template-columns: 1fr; }
      .config-list { grid-template-columns: 1fr; }
      .config-list dt { padding-bottom: 0; border-bottom: 0; }
    }
    @media (prefers-reduced-motion: reduce) { html { scroll-behavior: auto; } }
    @media print {
      body { background: white; font-size: 11px; }
      .hero { padding: 20px 0; }
      .controls, .detail-button, dialog { display: none; }
      .panel { box-shadow: none; break-inside: avoid; }
      th { position: static; }
    }
  </style>
</head>
<body>
  <header class="hero">
    <div class="wrap hero-grid">
      <div>
        <p class="eyebrow">EgoObjects · 实验产物审计</p>
        <h1>从实际配置出发的训练实验分析</h1>
        <p>覆盖 2026-09-25 至 09-29 启动的运行。目录名只用于定位时间范围；模型、训练配置、GPU、显存、耗时与指标全部回读自每次运行的配置快照和日志。</p>
      </div>
      <div class="hero-stamp"><strong>__RUN_COUNT__</strong><span>次完整运行 · __FAMILY_SUMMARY__</span></div>
    </div>
  </header>
  <div class="evidence-band">
    <div class="wrap"><strong>证据优先原则</strong><p>每条记录的模型与训练配置只读取该 run 在 <code>outputs/…/config.py</code> 或 <code>outputs/…/config.yaml</code> 保存的快照；同目录 <code>parameters.json</code> 仅用于一致性校验和补充运行元数据。仓库当前配置不参与配置判定，模型权重文件按要求忽略。</p></div>
  </div>
  <main class="wrap">
    <section aria-labelledby="overview-title">
      <div class="section-head"><h2 id="overview-title">结论概览</h2><p>这些是观察性对比。多项变量同时变化时，报告只陈述关联，不把性能差异归因于单一硬件或超参数。</p></div>
      <div class="summary-grid">
        <article class="summary"><span>最佳课程评估 mAP</span><strong>__BEST_MAP__</strong><small>__BEST_MODEL__ · __BEST_GPU__</small></article>
        <article class="summary"><span>累计训练时间</span><strong>__TOTAL_HOURS__ h</strong><small>18 次运行训练阶段之和，不含并行重叠校正</small></article>
        <article class="summary"><span>硬件覆盖</span><strong>2 类</strong><small>__GPU_SUMMARY__</small></article>
        <article class="summary"><span>证据完整性</span><strong>18 / 18</strong><small>均有配置快照、manifest、环境、训练日志和指标</small></article>
      </div>
      <div class="day-strip" aria-label="按实际启动日期统计">__DAY_ITEMS__</div>
      <p class="footnote">9 月 26 日没有新 run 启动；9 月 25 日启动的 Deformable DETR 跨日完成。这里按 manifest 的实际启动时间统计，不把日期文件夹等同于“每天都有实验”。</p>
    </section>

    <section aria-labelledby="ranking-title">
      <div class="section-head"><h2 id="ranking-title">性能排序与关键观察</h2><p>排序指标统一使用课程 evaluator 输出的 bbox mAP@0.50:0.95，而不是训练框架自己的 checkpoint fitness。</p></div>
      <div class="analysis-grid">
        <article class="panel"><h3>全部运行 · mAP 排序</h3><p class="panel-lede">同色代表同一模型家族；条形长度直接映射到 0–1 指标范围。</p><div class="rank-chart">__BAR_ROWS__</div></article>
        <aside class="findings" aria-label="关键发现">
          <div class="finding"><b>YOLO26 形成最高指标区间</b><p>最佳为 __YOLO_BEST__；6 次 YOLO26 运行均高于 0.84，但其模型尺寸、batch、epoch 与 GPU 同时变化。</p></div>
          <div class="finding"><b>Faster R-CNN 最高为 __RCNN_BEST__</b><p>20 epoch AdamW 双 A800 与 50 epoch AdamW 单 A800 都得到 0.783；增加 epoch 在当前两组混杂配置下没有体现更高 mAP。</p></div>
          <div class="finding"><b>Deformable DETR 最高为 __DETR_BEST__</b><p>相较未开启自动 LR 缩放的早期 0.002 运行，后续配置明显改善；但不能仅凭这组观察证明单一原因。</p></div>
          <div class="finding"><b>输入数据版本并不完全一致</b><p>仅部分运行记录了离线 Lanczos 放大预处理；其余运行没有该预处理元数据。跨运行指标比较必须同时查看每条记录的预处理说明。</p></div>
          <div class="finding"><b>50 epoch Faster R-CNN 保留 20-epoch 调度边界</b><p>202609290729 的解析后配置把训练延长到 50 epochs，但 MultiStepLR 仍为 end=20、milestones=[16,19]。这是实际配置事实，不代表运行失败。</p></div>
          <div class="finding alert"><b>需单独复核的异常运行</b><p>202609291554 的 Deformable DETR 在 2× RTX 3090、每卡 batch 12 下仅 0.032，与同配置谱系其他运行差距显著。它已完整结束，不应归类为运行错误。</p></div>
        </aside>
      </div>
    </section>

    <section aria-labelledby="efficiency-title">
      <div class="section-head"><h2 id="efficiency-title">训练时间 × 验证表现</h2><p>横轴使用对数尺度以同时容纳约 9 分钟到 27 小时的运行；点大小表示 GPU 数量。</p></div>
      <article class="panel">
        <div class="scatter-wrap"><svg id="scatter" viewBox="0 0 940 470" role="img" aria-labelledby="scatter-title scatter-desc"><title id="scatter-title">训练时间与验证 mAP 散点图</title><desc id="scatter-desc">每个点是一项实验，横轴为训练小时数的对数尺度，纵轴为 bbox mAP，颜色代表模型家族，点大小代表 GPU 数量。</desc></svg></div>
        <div class="legend"><span><i></i>YOLO26</span><span><i class="rcnn"></i>Faster R-CNN</span><span><i class="detr"></i>Deformable DETR</span><span>点面积随 GPU 数量增加</span></div>
      </article>
    </section>

    <section aria-labelledby="size-title">
      <div class="section-head"><h2 id="size-title">不同尺寸目标识别表现</h2><p>来自课程 evaluator 的 COCO AP，IoU=0.50:0.95、maxDets=100。S / M / L 使用 COCO 标准面积区间。</p></div>
      <article class="panel">
        <h3>18 次运行 · AP<sub>S</sub> / AP<sub>M</sub> / AP<sub>L</sub></h3>
        <p class="panel-lede">全部运行的算术均值为 S __MEAN_AP_S__、M __MEAN_AP_M__、L __MEAN_AP_L__。最佳分别为 S __BEST_AP_S__、M __BEST_AP_M__、L __BEST_AP_L__；__LARGE_LEAD_COUNT__/18 次运行均以 AP_L 为三个尺寸中最高。</p>
        <div class="size-chart" role="img" aria-label="18 次实验的小型、中型和大型目标平均精度条形对比">
          <div class="size-head"><span>实际模型 / 实验</span><span>AP_S</span><span>AP_M</span><span>AP_L</span></div>
          __SIZE_AP_ROWS__
        </div>
        <p class="callout compact"><strong>面积分桶：</strong>COCO small 为面积小于 32² px，medium 为 32²–96² px，large 为不小于 96² px。记录了离线图像放大的运行可能同时缩放标注框及面积，使部分实例跨越分桶边界；因此尺寸 AP 跨数据版本比较时应同时查看“离线预处理”。</p>
      </article>
    </section>

    <section aria-labelledby="ledger-title">
      <div class="section-head"><h2 id="ledger-title">实验台账</h2><p>显存均值是训练日志的代表性进程/每卡采样，不是多卡总显存。AP 列依次显示 mAP / AP50 / AP75。</p></div>
      <div class="controls" aria-label="实验筛选">
        <button class="filter" data-filter="all" aria-pressed="true">全部 18</button>
        <button class="filter" data-filter="yolo26" aria-pressed="false">YOLO26</button>
        <button class="filter" data-filter="faster-r-cnn" aria-pressed="false">Faster R-CNN</button>
        <button class="filter" data-filter="deformable-detr" aria-pressed="false">Deformable DETR</button>
        <button class="filter" data-filter="a800" aria-pressed="false">A800</button>
        <button class="filter" data-filter="3090" aria-pressed="false">RTX 3090</button>
      </div>
      <div class="table-shell">
        <table>
          <thead><tr><th>启动时间</th><th>实际模型</th><th>GPU 型号 / 数量</th><th class="numeric">平均显存</th><th class="numeric">训练耗时</th><th>实际训练配置</th><th class="numeric">mAP / AP50 / AP75</th><th class="numeric">AP_S / AP_M / AP_L</th><th>溯源</th></tr></thead>
          <tbody id="run-table">__TABLE_ROWS__</tbody>
        </table>
      </div>
      <p id="filter-status" class="footnote" role="status" aria-live="polite">显示 18 项实验。</p>
    </section>

    <section aria-labelledby="method-title">
      <div class="section-head"><h2 id="method-title">口径与限制</h2><p>报告生成器可重复运行；当 outputs 中的日志或配置更新时，重新生成即可刷新所有数值。</p></div>
      <div class="method-grid">
        <article class="method"><h3>配置确认</h3><p>MMDetection 的 detector、backbone、epoch、batch、优化器、学习率、调度器、精度与增强均从该 run 的解析后 <code>outputs/…/config.py</code> 提取。YOLO 的模型、epoch、batch、输入尺寸、AMP 与增强从该 run 的 <code>outputs/…/config.yaml</code> 提取；optimizer=auto 的最终解析结果来自同 run 的训练摘要。</p></article>
        <article class="method"><h3>显存均值</h3><p>MMDetection 对训练阶段所有 <code>Epoch(train) ... memory:</code> 样本取算术平均并由 MiB 换算 GiB；YOLO 对每 epoch 末的 <code>GPU_mem</code> 取平均。分布式日志只提供代表性进程值，因此不乘 GPU 数。</p></article>
        <article class="method"><h3>训练耗时</h3><p>使用 manifest 中 <code>training → trained</code> 的带时区时间戳相减，严格排除准备、独立验证推理、课程 evaluator、测试推理与提交导出的耗时。</p></article>
      </div>
      <p class="callout"><strong>解释边界：</strong>这些运行并非严格单变量消融。模型家族、参数量、GPU 型号/数量、每卡 batch、全局 batch、优化器与 epoch 经常同时变化。报告可用于筛选候选方案和发现异常，但因果判断需要固定其他变量后重跑。</p>
    </section>
  </main>
  __DIALOGS__
  <footer><div class="wrap"><p>生成时间：__GENERATED_AT__ · 数据范围：outputs/20260925—20260929 · 权重文件不参与检查</p></div></footer>
  <script id="report-data" type="application/json">__DATA_JSON__</script>
  <script>
    (() => {
      const runs = JSON.parse(document.getElementById('report-data').textContent);
      const colors = {'YOLO26':'#00a7a5','Faster R-CNN':'#376bd6','Deformable DETR':'#db5b4b'};
      const svg = document.getElementById('scatter');
      const NS = 'http://www.w3.org/2000/svg';
      const W = 940, H = 470, pad = {l:72,r:28,t:25,b:62};
      const hours = runs.map(r => r.training_hours).filter(v => v > 0);
      const minX = Math.log10(Math.min(...hours) * .85), maxX = Math.log10(Math.max(...hours) * 1.15);
      const yMax = 0.92;
      const x = v => pad.l + (Math.log10(v)-minX)/(maxX-minX)*(W-pad.l-pad.r);
      const y = v => H-pad.b-v/yMax*(H-pad.t-pad.b);
      const el = (name, attrs={}, text='') => { const n=document.createElementNS(NS,name); for(const [k,v] of Object.entries(attrs)) n.setAttribute(k,v); if(text)n.textContent=text; return n; };
      [0,.2,.4,.6,.8].forEach(t => {
        svg.append(el('line',{x1:pad.l,y1:y(t),x2:W-pad.r,y2:y(t),stroke:'#d7e1e3','stroke-width':1}));
        svg.append(el('text',{x:pad.l-12,y:y(t)+4,'text-anchor':'end',fill:'#60737a','font-size':12,'font-family':'ui-monospace'},t.toFixed(1)));
      });
      [.15,.3,.5,1,2,5,10,30].filter(t=>Math.log10(t)>=minX&&Math.log10(t)<=maxX).forEach(t => {
        svg.append(el('line',{x1:x(t),y1:pad.t,x2:x(t),y2:H-pad.b,stroke:'#e2e9eb','stroke-width':1}));
        svg.append(el('text',{x:x(t),y:H-pad.b+24,'text-anchor':'middle',fill:'#60737a','font-size':12,'font-family':'ui-monospace'},t+'h'));
      });
      svg.append(el('text',{x:18,y:(H-pad.b+pad.t)/2,transform:`rotate(-90 18 ${(H-pad.b+pad.t)/2})`,'text-anchor':'middle',fill:'#405860','font-size':13},'bbox mAP@0.50:0.95'));
      svg.append(el('text',{x:(pad.l+W-pad.r)/2,y:H-14,'text-anchor':'middle',fill:'#405860','font-size':13},'训练阶段耗时（对数尺度）'));
      runs.forEach(run => {
        if (!(run.training_hours > 0) || run.map == null) return;
        const circle = el('circle',{cx:x(run.training_hours),cy:y(run.map),r:5+Math.sqrt(run.gpu_count)*2.1,fill:colors[run.family],stroke:'#fff','stroke-width':2,tabindex:0});
        circle.append(el('title',{},`${run.id} · ${run.model} · ${run.duration_compact} · mAP ${run.map.toFixed(3)} · ${run.gpu}`));
        svg.append(circle);
      });

      const rows = [...document.querySelectorAll('#run-table tr')];
      const status = document.getElementById('filter-status');
      document.querySelectorAll('.filter').forEach(button => button.addEventListener('click', () => {
        document.querySelectorAll('.filter').forEach(item => item.setAttribute('aria-pressed','false'));
        button.setAttribute('aria-pressed','true');
        const filter = button.dataset.filter;
        let visible = 0;
        rows.forEach(row => {
          const show = filter === 'all' || row.dataset.family === filter || row.dataset.gpu === filter;
          row.classList.toggle('hidden', !show); if (show) visible++;
        });
        status.textContent = `显示 ${visible} 项实验。`;
      }));

      document.querySelectorAll('.detail-button').forEach(button => button.addEventListener('click', () => {
        document.getElementById(button.dataset.dialog).showModal();
      }));
      document.querySelectorAll('dialog').forEach(dialog => dialog.addEventListener('click', event => {
        const rect = dialog.getBoundingClientRect();
        if (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom) dialog.close();
      }));
    })();
  </script>
</body>
</html>'''
    replacements = {
        "__RUN_COUNT__": str(len(runs)),
        "__FAMILY_SUMMARY__": family_summary,
        "__BEST_MAP__": metric(best["map"]),
        "__BEST_MODEL__": escape(best["model"]),
        "__BEST_GPU__": escape(best["gpu"]),
        "__TOTAL_HOURS__": f"{total_training_seconds / 3600:.1f}",
        "__GPU_SUMMARY__": gpu_summary,
        "__DAY_ITEMS__": day_items,
        "__BAR_ROWS__": bar_rows(runs),
        "__SIZE_AP_ROWS__": size_ap_rows(runs),
        "__MEAN_AP_S__": metric(size_means["ap_s"]),
        "__MEAN_AP_M__": metric(size_means["ap_m"]),
        "__MEAN_AP_L__": metric(size_means["ap_l"]),
        "__BEST_AP_S__": f"{metric(size_best['ap_s']['ap_s'])}（{escape(size_best['ap_s']['id'])}）",
        "__BEST_AP_M__": f"{metric(size_best['ap_m']['ap_m'])}（{escape(size_best['ap_m']['id'])}）",
        "__BEST_AP_L__": f"{metric(size_best['ap_l']['ap_l'])}（{escape(size_best['ap_l']['id'])}）",
        "__LARGE_LEAD_COUNT__": str(large_lead_count),
        "__TABLE_ROWS__": table_rows(runs),
        "__DIALOGS__": run_dialogs(runs),
        "__DATA_JSON__": data_json,
        "__GENERATED_AT__": datetime.now().astimezone().isoformat(timespec="seconds"),
        "__YOLO_BEST__": f"{metric(yolo_best['map'])}（{escape(yolo_best['model'])}）",
        "__RCNN_BEST__": metric(rcnn_best["map"]),
        "__DETR_BEST__": metric(detr_best["map"]),
    }
    for token, value in replacements.items():
        html = html.replace(token, value)
    return html


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output or root / "docs" / "analysis" / "experiments_20260925_20260929.html"

    manifests = []
    for date_dir in DATE_DIRS:
        folder = root / "outputs" / date_dir
        if folder.exists():
            manifests.extend(folder.glob("*/*/manifest.json"))
    runs = [collect_run(path.parent, root) for path in sorted(manifests)]
    if not runs:
        raise SystemExit("No experiment manifests found in the requested date range")
    if len(runs) != 18:
        raise SystemExit(f"Expected 18 runs for this snapshot, found {len(runs)}")

    html = build_html(runs)
    forbidden_references = ("config_source", "/configs/baselines/", "configs/baselines/")
    found = [reference for reference in forbidden_references if reference in html]
    if found:
        raise SystemExit(f"Report contains repository-config references: {found}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")
    print(f"Wrote {output} ({len(runs)} runs)")


if __name__ == "__main__":
    main()
