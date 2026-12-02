"""Shared primitives for parsing contract files."""

import csv
import hashlib
import re
from collections.abc import Iterator
from pathlib import Path

from .constants import SPLITS

_SHA256 = re.compile(r"[0-9a-f]{64}")


def require_text(value: object, field: str) -> None:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{field} must be a nonempty string without outer whitespace")


def require_sha256(value: object, field: str) -> None:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ValueError(f"{field} must be a lowercase SHA-256 hex digest")


def require_split(split: str) -> None:
    if split not in SPLITS:
        raise ValueError(f"Invalid split: {split!r}")


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv_rows(
    path: str | Path, required_columns: tuple[str, ...],
) -> Iterator[tuple[tuple[str, ...], int, dict[str, str]]]:
    with Path(path).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        try:
            header = tuple(reader.fieldnames or ())
            if len(set(header)) != len(header):
                raise ValueError(f"{path}: duplicate CSV columns")
            missing = set(required_columns) - set(header)
            if missing:
                raise ValueError(f"{path}: missing CSV column(s): {sorted(missing)}")
            for row in reader:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError(f"{path}:{reader.line_num}: wrong number of CSV values")
                yield header, reader.line_num, row
        except csv.Error as exc:
            raise ValueError(f"{path}:{reader.line_num}: invalid CSV: {exc}") from exc
