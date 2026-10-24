#!/usr/bin/env python3
"""Train any frozen RF-DETR configuration with explicit, isolated run output."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path

from ego_detection.artifacts import file_sha256, write_json
from ego_detection.paths import PROJECT_ROOT, project_path, relocate


def load_settings(path):
    settings = relocate(json.loads(Path(path).read_text()))
    for key in ("dataset_dir",):
        settings["train"][key] = str(project_path(settings["train"][key]))
    return settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument("--deployment", type=Path,
                        default=PROJECT_ROOT / "outputs/rfdetr2xl_20261023_deploy")
    parser.add_argument("--accept-platform-model-license", action="store_true")
    args = parser.parse_args()
    if not args.accept_platform_model_license:
        parser.error("RF-DETR+ requires acceptance of PML-1.0 and a valid Roboflow account")
    settings = load_settings(args.config)
    training = dict(settings["train"], output_dir=str(args.run_dir.resolve()))
    if args.dataset_dir is not None:
        training["dataset_dir"] = str(args.dataset_dir.resolve())
    manifest_path = Path(training["dataset_dir"]) / "data_manifest.json"
    if not manifest_path.exists():
        manifest_path = args.deployment / "data_manifest.json"
    data_manifest = relocate(json.loads(manifest_path.read_text()))
    if Path(data_manifest["dataset"]).resolve() != Path(training["dataset_dir"]).resolve():
        parser.error("data manifest does not describe the requested dataset")
    for record in data_manifest["splits"].values():
        for path_key, hash_key in (("source_annotation", "source_sha256"),
                                   ("derived_annotation", "derived_sha256")):
            if file_sha256(record[path_key]) != record[hash_key]:
                parser.error(f"data manifest SHA256 mismatch: {record[path_key]}")
    if training.get("resume") is not None:
        parser.error("this entry point starts a new run; resume requires a separate output contract")
    expected_world = training["devices"] * training.get("num_nodes", 1)
    if int(os.environ.get("WORLD_SIZE", "0")) != expected_world:
        parser.error(f"launch with torchrun using {expected_world} ranks")
    for package, expected in settings["packages"].items():
        if importlib.metadata.version(package) != expected:
            parser.error(f"package version mismatch: {package} must be {expected}")
    pretrained = settings["pretrained"]
    weights = project_path(pretrained.get("local_path", args.deployment / "weights" / pretrained["filename"]))
    digest = hashlib.md5()
    with weights.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != pretrained["official_md5"]:
        parser.error("official pretrained weight MD5 mismatch")
    # Rank zero publishes the run before the distributed barrier; no run is overwritten.
    import torch
    from pytorch_lightning import seed_everything
    from rfdetr_plus import RFDETR2XLarge
    from ego_detection.rfdetr_optim import install_optimizer_audit

    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    torch.distributed.init_process_group(backend="nccl")
    rank = torch.distributed.get_rank()
    accepted = [None]
    if rank == 0:
        try:
            args.run_dir.mkdir(parents=True, exist_ok=False)
            write_json(args.run_dir / "launch_manifest.json", {
                "license_accepted_by_explicit_launch_flag": True,
                "user_asserts_valid_roboflow_account": True,
                "requested_training": training, "architecture": settings["architecture"],
                "config": str(args.config.resolve()), "config_sha256": file_sha256(args.config),
                "pretrained_sha256": file_sha256(weights),
                "data_manifest": data_manifest,
            })
        except Exception as error:
            accepted[0] = str(error)
    torch.distributed.broadcast_object_list(accepted, src=0)
    if accepted[0] is not None:
        raise RuntimeError(accepted[0])
    seed_everything(training["seed"], workers=True)
    model = RFDETR2XLarge(accept_platform_model_license=True,
                         pretrain_weights=str(weights), **settings["architecture"])
    install_optimizer_audit(training)
    model.train(**training)


if __name__ == "__main__":
    main()
