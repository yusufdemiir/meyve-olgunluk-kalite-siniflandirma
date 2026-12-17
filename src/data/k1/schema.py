"""Yalnız bu bağımsız K1 aday paketinin veri sözleşmesi; ortak ekip API'si değildir."""

import csv
from pathlib import Path, PurePosixPath

CLASS_MAPPING = {
    "ripeness": {"Unripe": 0, "Half_Ripe": 1, "Ripe": 2, "Overripe": 3},
    "quality": {"Class_A": 0, "Class_B": 1, "Defect": 2},
}
SPLITS = ("train", "val", "test")
MANIFEST_FIELDS = [
    "sample_id",
    "task",
    "dataset_id",
    "relative_path",
    "class_name",
    "label",
    "group_id",
    "split",
    "sha256",
]
LINEAGE_FIELDS = [
    "sample_id",
    "task",
    "dataset_id",
    "source_relative_path",
    "source_sha256",
    "relative_path",
    "sha256",
    "transform_id",
]
EXCLUSION_FIELDS = [
    "sample_id",
    "task",
    "dataset_id",
    "source_relative_path",
    "source_sha256",
    "class_name",
    "reason",
    "related_sample_ids",
    "review_notes",
]
TRANSFORM_ID = "identity_v1_no_cleanup"


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with Path(path).open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def safe_path(data_root, relative_path):
    p = PurePosixPath(relative_path)
    if not relative_path or p.is_absolute() or ".." in p.parts or "\\" in relative_path:
        raise ValueError(f"Güvensiz göreli yol: {relative_path}")
    root = Path(data_root).resolve()
    path = root.joinpath(*p.parts).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Veri kökü dışındaki yol/symlink: {relative_path}")
    return path


def check_record(row):
    if set(row) != set(MANIFEST_FIELDS):
        raise ValueError("Manifest alanları beklenen 9 alanla eşleşmiyor")
    task = row["task"]
    if task not in CLASS_MAPPING or row["class_name"] not in CLASS_MAPPING[task]:
        raise ValueError("Bilinmeyen task/sınıf")
    if int(row["label"]) != CLASS_MAPPING[task][row["class_name"]]:
        raise ValueError("Sınıf/etiket eşleşmesi yanlış")
    if row["split"] not in SPLITS:
        raise ValueError("Bilinmeyen split")
    if not row["sample_id"] or not row["group_id"]:
        raise ValueError("Boş sample_id/group_id")
    if len(row["sha256"]) != 64 or any(
        c not in "0123456789abcdef" for c in row["sha256"]
    ):
        raise ValueError("Geçersiz SHA-256")
    p = PurePosixPath(row["relative_path"])
    if p.is_absolute() or ".." in p.parts or "\\" in row["relative_path"]:
        raise ValueError("Güvensiz manifest yolu")
