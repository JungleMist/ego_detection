#!/usr/bin/env python3
"""Prepare RF-DETR data explicitly; importing this module has no side effects."""

import argparse
from pathlib import Path

from ego_detection.paths import PROJECT_ROOT
from ego_detection.rfdetr_data import prepare_rfdetr_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "resource/data")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = prepare_rfdetr_data(args.data_root, args.output)
    for split, record in report["splits"].items():
        print(f"{split}: {record['images']} images, {record['retained_boxes']} boxes")


if __name__ == "__main__":
    main()
