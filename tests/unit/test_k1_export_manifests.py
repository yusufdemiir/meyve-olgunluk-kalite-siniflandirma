import csv
import hashlib

import pytest

from src.common.constants import SPLITS, TASKS, get_class_mapping
from src.common.manifest import load_manifest
from src.common.schemas import MANIFEST_COLUMNS
from src.data.k1.export_manifests import export_task_manifests


def test_export_preserves_k1_assignments_and_namespaces_groups(tmp_path):
    source = tmp_path / "manifest.csv"
    original = {}
    with source.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for task in TASKS:
            for split in SPLITS:
                for name, label in get_class_mapping(task).items():
                    sample_id = f"{task}_{split}_{label}"
                    group = f"{task}_group_{split}_{label}"
                    original[sample_id] = (task, split, label, group)
                    writer.writerow(
                        {
                            "sample_id": sample_id,
                            "task": task,
                            "dataset_id": "fixture",
                            "relative_path": f"{sample_id}.png",
                            "class_name": name,
                            "label": label,
                            "group_id": group,
                            "split": split,
                            "sha256": hashlib.sha256(sample_id.encode()).hexdigest(),
                        }
                    )

    original_bytes = source.read_bytes()
    sha256 = hashlib.sha256(original_bytes).hexdigest()
    output_dir = tmp_path / "splits"

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        export_task_manifests(source, output_dir, expected_sha256="0" * 64)
    assert not output_dir.exists()

    report = export_task_manifests(source, output_dir, expected_sha256=sha256)
    derived = {}
    for task, metadata in report["manifests"].items():
        output_path = output_dir / metadata["file"]
        assert (
            metadata["sha256"] == hashlib.sha256(output_path.read_bytes()).hexdigest()
        )
        for row in load_manifest(output_path):
            prefix, group = row.group_id.split(":", 1)
            assert prefix == task == row.task
            derived[row.sample_id] = (row.task, row.split, row.label, group)
    assert derived == original
    assert source.read_bytes() == original_bytes

    with pytest.raises(FileExistsError):
        export_task_manifests(source, output_dir, expected_sha256=sha256)
