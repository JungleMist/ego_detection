#!/usr/bin/env python3
"""Convert YOLO label files using the canonical submission validator."""
import argparse
from pathlib import Path

from ego_detection.label_predictions import convert_label, organize
from ego_detection.paths import PROJECT_ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--labels', type=Path, default=PROJECT_ROOT/'resource/data/labels/test')
    parser.add_argument('--images', type=Path, default=PROJECT_ROOT/'resource/data/images/test')
    parser.add_argument('--metadata', type=Path, default=PROJECT_ROOT/'resource/data/test.json')
    parser.add_argument('--output', type=Path, default=PROJECT_ROOT/'outputs/reference_labels/test_predictions.csv')
    args = parser.parse_args()
    result = organize(args.labels, args.images, args.output, args.metadata)
    print(f"Saved {result['rows']} rows to {args.output}")


if __name__ == '__main__':
    main()
