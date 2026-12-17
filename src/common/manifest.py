"""Read and validate an immutable task manifest."""

from collections.abc import Iterable
from pathlib import Path
from unicodedata import normalize

from ._validation import (
    file_sha256,
    read_csv_rows,
    require_sha256,
    require_split,
    require_text,
)
from .constants import SPLITS, get_class_names, get_label
from .paths import resolve_under_root, validate_relative_path
from .schemas import MANIFEST_COLUMNS, ManifestRecord


def load_manifest(path: str | Path) -> list[ManifestRecord]:
    """Parse a CSV and validate its records without reading image files."""
    records = []
    for _, line, row in read_csv_rows(path, MANIFEST_COLUMNS):
        try:
            values = {key: row[key] for key in MANIFEST_COLUMNS}
            values["label"] = int(row["label"])
            records.append(ManifestRecord(**values))
        except ValueError as exc:
            raise ValueError(f"{path}:{line}: invalid label") from exc
    validate_manifest(records)
    return records


def validate_manifest(records: Iterable[ManifestRecord], *, final: bool = False) -> None:
    """Validate schema and leakage; final=True also requires all split/class pairs."""
    sample_ids = set()
    group_splits = {}
    hashes = {}
    paths = {}
    represented = set()
    manifest_task = None
    for record in records:
        for field in ("sample_id", "dataset_id", "group_id"):
            require_text(getattr(record, field), field)
        expected_label = get_label(record.task, record.class_name)
        require_split(record.split)
        require_sha256(record.sha256, "sha256")
        validate_relative_path(record.relative_path)
        if not record.group_id.startswith(f"{record.task}:") or not (
            record.group_id.split(":", 1)[1].strip()
        ):
            raise ValueError(f"group_id must use the {record.task}: namespace")
        if type(record.label) is not int or record.label != expected_label:
            raise ValueError(f"{record.sample_id}: label does not match class_name")
        if manifest_task is None:
            manifest_task = record.task
        if manifest_task != record.task:
            raise ValueError("A manifest must contain a single task")
        if record.sample_id in sample_ids:
            raise ValueError(f"Duplicate sample_id: {record.sample_id}")
        sample_ids.add(record.sample_id)

        path_key = normalize("NFC", record.relative_path).casefold()
        path_info = (record.relative_path, record.sha256)
        if paths.setdefault(path_key, path_info) != path_info:
            raise ValueError(f"Conflicting or case/Unicode-colliding path: {record.relative_path}")
        if group_splits.setdefault(record.group_id, record.split) != record.split:
            raise ValueError(f"Group leakage across splits: {record.group_id}")

        existing_split, existing_label = hashes.setdefault(
            record.sha256, (record.split, record.label),
        )
        if existing_label != record.label:
            raise ValueError(f"Conflicting labels for identical image: {record.sha256}")
        if existing_split != record.split:
            raise ValueError(f"Identical image leakage across splits: {record.sha256}")
        represented.add((record.split, record.class_name))

    if manifest_task is None:
        raise ValueError("Manifest contains no records")
    if final:
        expected = {
            (split, name) for split in SPLITS for name in get_class_names(manifest_task)
        }
        if missing := expected - represented:
            raise ValueError(f"Missing class representation by split: {sorted(missing)}")


def validate_manifest_files(
    records: Iterable[ManifestRecord], data_root: str | Path, *, verify_hashes: bool = True,
) -> None:
    """Audit file presence and, optionally, content; hash each resolved file once per call."""
    checked = {}
    for record in records:
        path = resolve_under_root(data_root, record.relative_path)
        if path not in checked:
            if not path.is_file():
                raise FileNotFoundError(f"{record.sample_id}: image file not found: {path}")
            checked[path] = file_sha256(path) if verify_hashes else None
        if verify_hashes and checked[path] != record.sha256:
            raise ValueError(f"{record.sample_id}: file SHA-256 mismatch: {path}")


def get_split_records(
    records: Iterable[ManifestRecord], task: str, split: str,
) -> list[ManifestRecord]:
    get_class_names(task)
    require_split(split)
    return [record for record in records if record.task == task and record.split == split]


def calculate_manifest_hash(path: str | Path) -> str:
    """Hash exact on-disk bytes, including newline and encoding bytes."""
    return file_sha256(path)
