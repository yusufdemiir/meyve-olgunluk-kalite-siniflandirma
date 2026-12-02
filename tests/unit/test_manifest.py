import hashlib
from dataclasses import replace

import pytest

from src.common import manifest
from tests.fixtures.synthetic import write_manifest


def test_manifest_round_trip_and_final_coverage(tmp_path, manifest_rows):
    path = tmp_path / "frozen.csv"
    write_manifest(path, manifest_rows)
    records = manifest.load_manifest(path)
    assert records == manifest_rows
    manifest.validate_manifest(records, final=True)
    manifest.validate_manifest_files(records, tmp_path)
    assert len(manifest.get_split_records(records, "ripeness", "val")) == 4
    assert manifest.calculate_manifest_hash(path) == hashlib.sha256(path.read_bytes()).hexdigest()


def test_manifest_hash_respects_actual_line_endings(tmp_path, manifest_rows):
    path = tmp_path / "frozen.csv"
    write_manifest(path, manifest_rows)
    lf_hash = manifest.calculate_manifest_hash(path)
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    assert manifest.calculate_manifest_hash(path) != lf_hash


@pytest.mark.parametrize(("header", "message"), [
    ("sample_id,task\n", "missing CSV column"),
    ("sample_id,sample_id\n", "duplicate CSV columns"),
])
def test_invalid_header(tmp_path, header, message):
    path = tmp_path / "manifest.csv"
    path.write_text(header, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        manifest.load_manifest(path)


@pytest.mark.parametrize(("changes", "message"), [
    ({"sample_id": "ripeness-train-1"}, "Duplicate sample_id"),
    ({"label": 1}, "label does not match"),
    ({"task": "other"}, "Unknown task"),
    ({"split": "validation"}, "Invalid split"),
    ({"sha256": "not-a-hash"}, "SHA-256"),
    ({"group_id": ""}, "group_id"),
    ({"group_id": "quality:sample"}, "namespace"),
    ({"relative_path": "../escape.png"}, "Unsafe relative path"),
    ({"relative_path": "C:/escape.png"}, "Unsafe relative path"),
    ({"relative_path": "RIPENESS/train/1.png"}, "case/Unicode-colliding"),
])
def test_invalid_manifest_rows(manifest_rows, changes, message):
    manifest_rows[0] = replace(manifest_rows[0], **changes)
    with pytest.raises(ValueError, match=message):
        manifest.validate_manifest(manifest_rows)


def test_group_leakage(manifest_rows):
    manifest_rows[4] = replace(manifest_rows[4], group_id=manifest_rows[0].group_id)
    with pytest.raises(ValueError, match="Group leakage"):
        manifest.validate_manifest(manifest_rows)


def test_identical_image_leakage(manifest_rows):
    manifest_rows[4] = replace(manifest_rows[4], sha256=manifest_rows[0].sha256)
    with pytest.raises(ValueError, match="Identical image leakage"):
        manifest.validate_manifest(manifest_rows)


def test_conflicting_labels(manifest_rows):
    manifest_rows[1] = replace(manifest_rows[1], sha256=manifest_rows[0].sha256)
    with pytest.raises(ValueError, match="Conflicting labels"):
        manifest.validate_manifest(manifest_rows)


def test_final_missing_class(manifest_rows):
    records = manifest_rows[:-1]
    manifest.validate_manifest(records)
    with pytest.raises(ValueError, match="Missing class representation"):
        manifest.validate_manifest(records, final=True)


def test_missing_image(tmp_path, manifest_rows):
    (tmp_path / manifest_rows[0].relative_path).unlink()
    with pytest.raises(FileNotFoundError, match="image file not found"):
        manifest.validate_manifest_files(manifest_rows, tmp_path)


def test_wrong_file_hash(tmp_path, manifest_rows):
    (tmp_path / manifest_rows[0].relative_path).write_bytes(b"altered")
    manifest.validate_manifest_files(manifest_rows, tmp_path, verify_hashes=False)
    with pytest.raises(ValueError, match="file SHA-256 mismatch"):
        manifest.validate_manifest_files(manifest_rows, tmp_path)


def test_hashes_each_resolved_file_once(tmp_path, manifest_rows, monkeypatch):
    actual_file_sha256 = manifest.file_sha256
    paths = []

    def count_hash(path):
        paths.append(path)
        return actual_file_sha256(path)

    monkeypatch.setattr(manifest, "file_sha256", count_hash)
    row = manifest_rows[0]
    manifest.validate_manifest_files([row, replace(row, sample_id="same-path")], tmp_path)
    assert paths == [tmp_path / row.relative_path]
