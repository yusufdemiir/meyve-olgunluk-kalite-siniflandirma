"""Validate JSON metadata and file references without deserializing models."""

import json
import math
import re
from pathlib import Path, PureWindowsPath
from uuid import uuid4

from ._validation import file_sha256, require_sha256, require_split, require_text
from .constants import ABLATION_RESOLUTIONS, get_num_classes, validate_class_mapping
from .paths import resolve_under_root, validate_relative_path
from .reproducibility import validate_seed
from .schemas import SCHEMA_VERSION, CheckpointMetadata, ExperimentMetadata

RUN_STATUSES = ("running", "completed", "failed", "interrupted")
CHECKPOINT_METADATA_PATH = "checkpoint/metadata.json"
_GIT_HASH = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")


def new_run_id() -> str:
    """Create a UUID-based experiment ID."""
    return uuid4().hex


def _require_component(value: str, field: str) -> None:
    require_text(value, field)
    validate_relative_path(value)
    if "/" in value:
        raise ValueError(f"{field} must be a single portable path component")


def create_run_directory(results_root: str | Path, *, task: str, model_name: str) -> Path:
    """Reserve a new task/model/run directory. A collision raises FileExistsError."""
    get_num_classes(task)
    _require_component(model_name, "model_name")
    run_id = new_run_id()
    root = Path(results_root).resolve()
    relative_path = f"{task}/{model_name}/{run_id}"
    path = resolve_under_root(root, relative_path)
    if path != root / relative_path:
        raise ValueError("Run directory must not resolve to a different location")
    path.mkdir(parents=True, exist_ok=False)
    return path


def prediction_filename(split: str) -> str:
    require_split(split)
    return f"predictions_{split}.csv"


def _json_object(value: object, field: str, *, nonempty: bool = False) -> None:
    if not isinstance(value, dict) or (nonempty and not value):
        raise ValueError(f"{field} must be {'a nonempty' if nonempty else 'a'} JSON object")
    try:
        json.dumps(value, allow_nan=False)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"{field} must be JSON-serializable with finite numbers") from exc


def _text_map(value: object, field: str) -> None:
    _json_object(value, field, nonempty=True)
    for key, item in value.items():
        require_text(key, field)
        require_text(item, field)


def _reject_absolute_paths(value: object, field: str) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            _reject_absolute_paths(item, f"{field}.{key}")
    elif isinstance(value, (list, tuple)):
        for item in value:
            _reject_absolute_paths(item, field)
    elif isinstance(value, str) and (
        value.startswith(("/", "\\")) or PureWindowsPath(value).drive
    ):
        raise ValueError(f"{field} must not contain a machine-specific absolute path")


def _resolution(value: object) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 2
        and all(type(size) is int and size > 0 for size in value)
    )


def _finite_number(value: object) -> bool:
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _has_measurement(value: object) -> bool:
    if isinstance(value, dict):
        return any(_has_measurement(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_has_measurement(item) for item in value)
    return _finite_number(value)


def _validate_common(
    metadata: dict,
    required: frozenset[str],
    expected_task: str | None,
    expected_manifest_hash: str | None,
    expected_dataset_version: str | None,
) -> None:
    if not isinstance(metadata, dict):
        raise ValueError("Metadata must be a JSON object")
    if missing := required - metadata.keys():
        raise ValueError(f"Missing metadata fields: {sorted(missing)}")
    version = metadata["schema_version"]
    if type(version) is not int or version != SCHEMA_VERSION:
        raise ValueError(f"Unsupported schema_version: {version!r}")
    get_num_classes(metadata["task"])
    require_text(metadata["dataset_version"], "dataset_version")
    require_sha256(metadata["split_manifest_hash"], "split_manifest_hash")
    commit = metadata["git_commit"]
    if not isinstance(commit, str) or not _GIT_HASH.fullmatch(commit):
        raise ValueError("git_commit must be a full hexadecimal Git object ID")
    expected = {
        "task": expected_task,
        "split_manifest_hash": expected_manifest_hash,
        "dataset_version": expected_dataset_version,
    }
    for field, value in expected.items():
        if value is not None and metadata[field] != value:
            raise ValueError(f"{field} does not match the expected value")


def validate_run_metadata(
    metadata: ExperimentMetadata, *, expected_task: str | None = None,
    expected_manifest_hash: str | None = None, expected_dataset_version: str | None = None,
) -> None:
    """Validate structure and status consistency, independently of file existence."""
    _validate_common(
        metadata, ExperimentMetadata.__required_keys__, expected_task,
        expected_manifest_hash, expected_dataset_version,
    )
    require_text(metadata["python_version"], "python_version")
    _require_component(metadata["run_id"], "run_id")
    _require_component(metadata["model_name"], "model_name")
    _json_object(metadata["config"], "config")
    _reject_absolute_paths(metadata["config"], "config")
    if metadata["seed"] is None:
        require_text(metadata["config"].get("seed_reason"), "config.seed_reason")
    else:
        validate_seed(metadata["seed"])
    resolution = metadata["input_resolution"]
    if resolution is not None and not _resolution(resolution):
        raise ValueError("input_resolution must be [height, width] or null")
    if "ablation_resolutions" in metadata["config"]:
        size = metadata["config"].get("input_resolution")
        if (
            metadata["task"] != "quality" or metadata["seed"] is None
            or type(size) is not int or size not in ABLATION_RESOLUTIONS
            or resolution != [size, size]
        ):
            raise ValueError("Quality ablation requires its configured resolution and run seed")
    _text_map(metadata["hardware"], "hardware")
    _text_map(metadata["library_versions"], "library_versions")
    duration = metadata["training_duration_seconds"]
    if duration is not None and (not _finite_number(duration) or duration < 0):
        raise ValueError("training_duration_seconds must be finite and nonnegative")
    for field in ("validation_metrics", "test_metrics"):
        if metadata[field] is not None:
            _json_object(metadata[field], field, nonempty=True)
    if metadata["checkpoint_path"] is not None:
        validate_relative_path(metadata["checkpoint_path"])
        if metadata["checkpoint_path"] != CHECKPOINT_METADATA_PATH:
            raise ValueError(f"checkpoint_path must be {CHECKPOINT_METADATA_PATH}")
    _json_object(metadata["prediction_paths"], "prediction_paths")
    for split, path in metadata["prediction_paths"].items():
        validate_relative_path(path)
        if path != prediction_filename(split):
            raise ValueError(f"{split} prediction path must be {prediction_filename(split)}")
    frozen = metadata["test_protocol_frozen"]
    if type(frozen) is not bool:
        raise ValueError("test_protocol_frozen must be a boolean")
    if not frozen and (
        "test" in metadata["prediction_paths"] or metadata["test_metrics"] is not None
    ):
        raise ValueError("Test outputs require a frozen model and experiment protocol")
    if metadata["status"] not in RUN_STATUSES:
        raise ValueError(f"Invalid experiment status: {metadata['status']!r}")
    if metadata["status_detail"] is not None:
        require_text(metadata["status_detail"], "status_detail")
    if metadata["status"] == "completed" and (
        duration is None
        or not any(_has_measurement(metadata[field]) for field in (
            "validation_metrics", "test_metrics",
        ))
    ):
        raise ValueError("A completed run requires measured duration and metrics")


def validate_run_outputs(metadata: ExperimentMetadata, run_dir: str | Path) -> None:
    """Check files relative to one run, including its checkpoint without deserialization."""
    validate_run_metadata(metadata)
    for path in metadata["prediction_paths"].values():
        resolved = resolve_under_root(run_dir, path)
        if not resolved.is_file():
            raise FileNotFoundError(f"Declared run output not found: {resolved}")
    run_record = resolve_under_root(run_dir, "run.json")
    if not run_record.is_file():
        raise FileNotFoundError(f"Run metadata file not found: {run_record}")
    if metadata["checkpoint_path"] is None:
        return
    checkpoint_path = resolve_under_root(run_dir, metadata["checkpoint_path"])
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    validate_checkpoint_metadata(
        checkpoint, expected_task=metadata["task"],
        expected_manifest_hash=metadata["split_manifest_hash"],
        expected_dataset_version=metadata["dataset_version"],
        expected_resolution=tuple(metadata["input_resolution"]) if metadata["input_resolution"] else None,
    )
    if checkpoint["git_commit"] != metadata["git_commit"] or checkpoint["training_seed"] != metadata["seed"]:
        raise ValueError("Checkpoint commit and training seed must match the run")
    validate_checkpoint_file(checkpoint, run_dir)


def validate_checkpoint_metadata(
    metadata: CheckpointMetadata, *, expected_task: str | None = None,
    expected_manifest_hash: str | None = None, expected_dataset_version: str | None = None,
    expected_architecture: str | None = None, expected_resolution: tuple[int, int] | None = None,
) -> None:
    _validate_common(
        metadata, CheckpointMetadata.__required_keys__, expected_task,
        expected_manifest_hash, expected_dataset_version,
    )
    require_text(metadata["architecture"], "architecture")
    if expected_architecture is not None and metadata["architecture"] != expected_architecture:
        raise ValueError("architecture does not match the expected value")
    validate_class_mapping(metadata["task"], metadata["class_mapping"])
    weights = metadata["state_dict_path"]
    validate_relative_path(weights)
    if not weights.startswith("checkpoint/") or weights.count("/") != 1 or weights == CHECKPOINT_METADATA_PATH:
        raise ValueError("state_dict_path must name a weights file directly inside checkpoint/")
    require_sha256(metadata["state_dict_sha256"], "state_dict_sha256")
    resolution = metadata["input_resolution"]
    if not _resolution(resolution):
        raise ValueError("input_resolution must be [height, width] with positive integers")
    if expected_resolution is not None and tuple(resolution) != expected_resolution:
        raise ValueError("input_resolution does not match the expected value")
    for field in ("preprocessing_config", "experiment_config"):
        _json_object(metadata[field], field, nonempty=True)
        _reject_absolute_paths(metadata[field], field)
    validate_seed(metadata["training_seed"])
    epoch = metadata["best_epoch"]
    if type(epoch) is not int or epoch < 1:
        raise ValueError("best_epoch must be a positive, one-based integer")
    metric = metadata["validation_metric"]
    _json_object(metric, "validation_metric", nonempty=True)
    require_text(metric.get("name"), "validation_metric.name")
    if not _finite_number(metric.get("value")):
        raise ValueError("validation_metric.value must be finite")


def validate_checkpoint_file(metadata: CheckpointMetadata, run_dir: str | Path) -> Path:
    """Check file containment, presence and SHA-256 without opening model objects."""
    validate_checkpoint_metadata(metadata)
    path = resolve_under_root(run_dir, metadata["state_dict_path"])
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint weights not found: {path}")
    if file_sha256(path) != metadata["state_dict_sha256"]:
        raise ValueError(f"Checkpoint weights SHA-256 mismatch: {path}")
    return path
