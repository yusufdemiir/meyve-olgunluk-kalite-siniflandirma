import hashlib
import json

import pytest

from src.common import artifacts
from src.common.artifacts import (
    create_run_directory,
    new_run_id,
    validate_checkpoint_file,
    validate_checkpoint_metadata,
    validate_run_metadata,
    validate_run_outputs,
)
from tests.fixtures.metadata import synthetic_checkpoint, synthetic_run


def test_valid_metadata_and_unique_run_ids():
    validate_run_metadata(synthetic_run("quality"), expected_task="quality")
    validate_checkpoint_metadata(
        synthetic_checkpoint("ripeness"), expected_task="ripeness",
        expected_resolution=(224, 224),
    )
    assert new_run_id() != new_run_id()


@pytest.mark.parametrize("status", ["failed", "interrupted"])
def test_unsuccessful_status_needs_no_fabricated_results(status):
    metadata = synthetic_run("quality")
    metadata.update(status=status, status_detail="Synthetic failure")
    validate_run_metadata(metadata)


def test_no_results_cannot_complete():
    metadata = synthetic_run("quality")
    metadata.update(status="completed", training_duration_seconds=0, test_protocol_frozen=True)
    with pytest.raises(ValueError, match="measured duration and metrics"):
        validate_run_metadata(metadata)
    metadata["test_metrics"] = {"macro_f1": None}
    with pytest.raises(ValueError, match="measured duration and metrics"):
        validate_run_metadata(metadata)


@pytest.mark.parametrize(("field", "value", "message"), [
    ("schema_version", 1, "schema_version"),
    ("status", "success", "experiment status"),
    ("training_duration_seconds", -2, "nonnegative"),
    ("git_commit", "main", "git_commit"),
    ("run_id", "../outside", "Unsafe relative path"),
])
def test_invalid_run_metadata(field, value, message):
    metadata = synthetic_run("quality")
    metadata[field] = value
    with pytest.raises(ValueError, match=message):
        validate_run_metadata(metadata)


def test_run_cross_reference_and_required_fields(tmp_path):
    metadata = synthetic_run("quality")
    with pytest.raises(ValueError, match="task does not match"):
        validate_run_metadata(metadata, expected_task="ripeness")
    with pytest.raises(ValueError, match="split_manifest_hash"):
        validate_run_metadata(metadata, expected_manifest_hash="d" * 64)
    metadata["prediction_paths"] = {"test": "predictions_test.csv"}
    metadata["test_protocol_frozen"] = True
    with pytest.raises(FileNotFoundError, match="Declared run output"):
        validate_run_outputs(metadata, tmp_path)
    del metadata["hardware"]
    with pytest.raises(ValueError, match="Missing metadata fields.*hardware"):
        validate_run_metadata(metadata)


@pytest.mark.parametrize(("field", "value", "message"), [
    ("class_mapping", {"Class_A": 1, "Class_B": 0, "Defect": 2}, "class_mapping"),
    ("input_resolution", [224, True], "input_resolution"),
    ("best_epoch", 0, "best_epoch"),
    ("validation_metric", {"name": "macro_f1", "value": float("inf")}, "finite"),
])
def test_invalid_checkpoint_metadata(field, value, message):
    metadata = synthetic_checkpoint("quality")
    metadata[field] = value
    with pytest.raises(ValueError, match=message):
        validate_checkpoint_metadata(metadata)


def test_check_weights_as_bytes_without_deserialization(tmp_path):
    metadata = synthetic_checkpoint("quality")
    path = tmp_path / metadata["state_dict_path"]
    path.parent.mkdir()
    path.write_bytes(b"synthetic bytes")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        validate_checkpoint_file(metadata, tmp_path)
    metadata["state_dict_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    assert validate_checkpoint_file(metadata, tmp_path) == path


def test_existing_run_directory_is_not_reused(tmp_path, monkeypatch):
    monkeypatch.setattr(artifacts, "new_run_id", lambda: "fixed-id")
    run_dir = create_run_directory(tmp_path, task="quality", model_name="clip_vit_b32")
    assert run_dir == tmp_path / "quality" / "clip_vit_b32" / "fixed-id"
    (run_dir / "run.json").write_text("existing", encoding="utf-8")
    with pytest.raises(FileExistsError):
        create_run_directory(tmp_path, task="quality", model_name="clip_vit_b32")
    assert (run_dir / "run.json").read_text(encoding="utf-8") == "existing"


def test_run_and_checkpoint_can_be_moved_together(tmp_path):
    run_dir = create_run_directory(tmp_path / "results", task="quality", model_name="efficientnet_b0")
    run = synthetic_run("quality")
    run.update(
        run_id=run_dir.name, model_name="efficientnet_b0",
        checkpoint_path="checkpoint/metadata.json",
        prediction_paths={"val": "predictions_val.csv", "test": "predictions_test.csv"},
        test_protocol_frozen=True,
    )
    checkpoint = synthetic_checkpoint("quality")
    weights = run_dir / checkpoint["state_dict_path"]
    weights.parent.mkdir()
    weights.write_bytes(b"synthetic checkpoint bytes")
    checkpoint["state_dict_sha256"] = hashlib.sha256(weights.read_bytes()).hexdigest()
    checkpoint_file = run_dir / run["checkpoint_path"]
    checkpoint_file.write_text(json.dumps(checkpoint), encoding="utf-8")
    for filename in run["prediction_paths"].values():
        (run_dir / filename).touch()
    (run_dir / "run.json").write_text(json.dumps(run), encoding="utf-8")
    validate_run_outputs(run, run_dir)

    moved = run_dir.rename(tmp_path / "moved")
    validate_run_outputs(run, moved)
    checkpoint["training_seed"] = 123
    (moved / run["checkpoint_path"]).write_text(json.dumps(checkpoint), encoding="utf-8")
    with pytest.raises(ValueError, match="commit and training seed"):
        validate_run_outputs(run, moved)


@pytest.mark.parametrize(("changes", "message"), [
    ({"checkpoint_path": "checkpoints/model.json"}, "checkpoint_path must be"),
    ({"checkpoint_path": "../other/metadata.json"}, "Unsafe relative path"),
    ({"prediction_paths": {"val": "C:/data/predictions_val.csv"}}, "Unsafe relative path"),
    ({"prediction_paths": {"val": "predictions_test.csv"}}, "val prediction path"),
    ({"prediction_paths": {"test": "predictions_test.csv"}}, "require a frozen"),
    ({"test_metrics": {"macro_f1": 0.5}}, "require a frozen"),
    ({"config": {"data_root": "/content/drive/MyDrive"}}, "absolute path"),
    ({"config": {"nested": ["D:/local/data"]}}, "absolute path"),
    ({"model_name": "bad/model"}, "portable path component"),
])
def test_invalid_run_paths_and_unfrozen_test(changes, message):
    run = synthetic_run("quality")
    run.update(changes)
    with pytest.raises(ValueError, match=message):
        validate_run_metadata(run)


def test_zero_shot_run_can_complete_without_checkpoint(tmp_path):
    run = synthetic_run("quality")
    run.update(
        model_name="clip_vit_b32", input_resolution=None, training_duration_seconds=0,
        status="completed", validation_metrics={"macro_f1": 0.5},
        prediction_paths={"val": "predictions_val.csv"},
    )
    (tmp_path / "predictions_val.csv").touch()
    with pytest.raises(FileNotFoundError, match="Run metadata file not found"):
        validate_run_outputs(run, tmp_path)
    (tmp_path / "run.json").write_text(json.dumps(run), encoding="utf-8")
    validate_run_outputs(run, tmp_path)


def test_ablation_metadata_records_resolution_and_seed():
    run = synthetic_run("quality")
    run.update(config={"input_resolution": 384, "ablation_resolutions": [128, 224, 384]})
    with pytest.raises(ValueError, match="configured resolution and run seed"):
        validate_run_metadata(run)
    run["input_resolution"] = [384, 384]
    validate_run_metadata(run)
    run["seed"] = None
    run["config"]["seed_reason"] = "synthetic"
    with pytest.raises(ValueError, match="configured resolution and run seed"):
        validate_run_metadata(run)


@pytest.mark.parametrize("path", ["model.pt", "checkpoint/metadata.json", "checkpoint/sub/model.pt"])
def test_checkpoint_weights_must_be_next_to_metadata(path):
    checkpoint = synthetic_checkpoint("quality")
    checkpoint["state_dict_path"] = path
    with pytest.raises(ValueError, match="directly inside checkpoint"):
        validate_checkpoint_metadata(checkpoint)
