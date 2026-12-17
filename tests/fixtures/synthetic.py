"""Deterministic CSV rows and tiny RGB images for tests."""

import csv
import hashlib
import struct
import zlib
from dataclasses import astuple
from pathlib import Path

from src.common.constants import SPLITS, get_class_names
from src.common.schemas import MANIFEST_COLUMNS, ManifestRecord, PredictionRecord


def _rgb_png(red: int, green: int, blue: int) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(bytes((0, red, green, blue))))
        + chunk(b"IEND", b"")
    )


def make_manifest(root: Path, task: str) -> list[ManifestRecord]:
    records = []
    for split_index, split in enumerate(SPLITS):
        for label, name in enumerate(get_class_names(task)):
            content = _rgb_png(split_index, label, len(get_class_names(task)))
            relative_path = f"{task}/{split}/{label}.png"
            path = root / relative_path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            sample_id = f"{task}-{split}-{label}"
            records.append(ManifestRecord(
                sample_id, task, "synthetic", relative_path, name, label,
                f"{task}:{split}-{label}", split, hashlib.sha256(content).hexdigest(),
            ))
    return records


def write_manifest(path: Path, records: list[ManifestRecord]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(MANIFEST_COLUMNS)
        writer.writerows(map(astuple, records))


def synthetic_predictions(records: list[ManifestRecord]) -> list[PredictionRecord]:
    return [
        PredictionRecord(
            row.sample_id, row.task, row.split, row.label, row.label, 1.0,
            tuple(float(index == row.label) for index in range(len(get_class_names(row.task)))),
        )
        for row in records
    ]
