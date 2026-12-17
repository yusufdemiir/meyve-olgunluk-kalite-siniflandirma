"""Extract HSV and uniform LBP features from K1 manifest selections."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL.Image import Image
from skimage.feature import local_binary_pattern

from src.common.constants import TASKS
from src.common.manifest import calculate_manifest_hash

DEFAULT_LONG_SIDE = 256
HSV_BINS = (18, 16, 16)
HSV_UPPER_BOUNDS = (180, 256, 256)
LBP_POINTS = 8
LBP_RADIUS = 1
LBP_BINS = LBP_POINTS + 2


def _rgb_array(image: Image | np.ndarray) -> np.ndarray:
    rgb = np.asarray(image)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.size == 0:
        raise ValueError("Expected a nonempty 8-bit RGB image (height, width, 3)")
    return rgb


def resize_rgb(image: Image | np.ndarray, *, long_side: int = DEFAULT_LONG_SIDE) -> np.ndarray:
    """Resize the full RGB frame, preserving aspect ratio up to pixel rounding."""
    if type(long_side) is not int or long_side < 1:
        raise ValueError("long_side must be a positive integer")
    rgb = _rgb_array(image)
    height, width = rgb.shape[:2]
    current = max(height, width)
    if current == long_side:
        return rgb
    scale = long_side / current
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.resize(rgb, size, interpolation=interpolation)


def _l1(histogram: np.ndarray) -> np.ndarray:
    histogram = histogram.astype(np.float32, copy=False)
    return histogram / histogram.sum()


def hsv_histogram(image: Image | np.ndarray) -> np.ndarray:
    """Return 50 features in H, S, V order, with each channel normalized separately."""
    hsv = cv2.cvtColor(_rgb_array(image), cv2.COLOR_RGB2HSV)
    histograms = [
        _l1(cv2.calcHist([hsv], [channel], None, [bins], [0, upper]).ravel())
        for channel, (bins, upper) in enumerate(zip(HSV_BINS, HSV_UPPER_BOUNDS, strict=True))
    ]
    return np.concatenate(histograms)


def lbp_histogram(image: Image | np.ndarray) -> np.ndarray:
    """Return a normalized 10-bin uniform LBP histogram from uint8 grayscale."""
    gray = cv2.cvtColor(_rgb_array(image), cv2.COLOR_RGB2GRAY)
    codes = local_binary_pattern(gray, LBP_POINTS, LBP_RADIUS, method="uniform")
    return _l1(np.bincount(codes.astype(np.intp).ravel(), minlength=LBP_BINS))


def extract_features(image: Image | np.ndarray, *, long_side: int = DEFAULT_LONG_SIDE) -> np.ndarray:
    """Return the 60-element float32 vector for one full-frame RGB image."""
    rgb = resize_rgb(image, long_side=long_side)
    return np.concatenate((hsv_histogram(rgb), lbp_histogram(rgb)))


def extract_dataset_features(
    dataset, *, long_side: int = DEFAULT_LONG_SIDE, limit: int | None = None,
) -> dict[str, np.ndarray]:
    """Extract feature rows and aligned metadata in K1 FruitDataset order."""
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    records = dataset.records[:limit]
    if not records:
        raise ValueError("No manifest records to extract")
    return {
        "features": np.stack([
            extract_features(dataset.get_rgb(index), long_side=long_side)
            for index in range(len(records))
        ]),
        "sample_id": np.asarray([row["sample_id"] for row in records]),
        "task": np.asarray([row["task"] for row in records]),
        "split": np.asarray([row["split"] for row in records]),
        "label": np.asarray([int(row["label"]) for row in records], dtype=np.int64),
        "group_id": np.asarray([row["group_id"] for row in records]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path, help="Original K1 manifest.csv")
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--split", required=True, choices=("train", "val"))
    parser.add_argument("--long-side", type=int, default=DEFAULT_LONG_SIDE)
    parser.add_argument("--limit", type=int, help="Optional number of rows for a smoke test")
    parser.add_argument("--output", type=Path, help="Optional path for a new NPZ file")
    args = parser.parse_args()
    if args.output and args.output.suffix.lower() != ".npz":
        parser.error("--output must be an .npz path")

    k1_dir = args.manifest.resolve().parent
    if not (k1_dir / "dataset.py").is_file():
        parser.error("--manifest must refer to the K1 CSV beside dataset.py")
    sys.path.insert(0, str(k1_dir))
    try:
        from dataset import FruitDataset
    finally:
        sys.path.pop(0)

    manifest_sha256 = calculate_manifest_hash(args.manifest)
    dataset = FruitDataset(args.manifest, args.data_root, task=args.task, split=args.split)
    start = perf_counter()
    rows = extract_dataset_features(dataset, long_side=args.long_side, limit=args.limit)
    elapsed = perf_counter() - start
    features = rows["features"]
    if not np.isfinite(features).all():
        raise ValueError("Feature extraction produced NaN or infinity")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as output:
            np.savez(output, **rows, manifest_sha256=manifest_sha256, long_side=args.long_side)
    print(json.dumps({
        "task": args.task,
        "split": args.split,
        "shape": list(features.shape),
        "dtype": str(features.dtype),
        "finite": True,
        "seconds": round(elapsed, 3),
        "manifest_sha256": manifest_sha256,
        "output": str(args.output) if args.output else None,
    }))


if __name__ == "__main__":
    main()
