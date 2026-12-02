"""Metadata factories for assertions only, never for research reporting."""

from src.common.artifacts import new_run_id
from src.common.constants import get_class_mapping
from src.common.schemas import SCHEMA_VERSION


def synthetic_run(task, manifest_hash="a" * 64):
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": new_run_id(),
        "model_name": "synthetic",
        "task": task,
        "seed": 42,
        "input_resolution": [224, 224],
        "dataset_version": "synthetic-v1",
        "split_manifest_hash": manifest_hash,
        "git_commit": "b" * 40,
        "config": {"synthetic": True},
        "training_duration_seconds": None,
        "hardware": {"device": "CPU"},
        "python_version": "synthetic",
        "library_versions": {"test-dependency": "synthetic"},
        "validation_metrics": None,
        "test_metrics": None,
        "checkpoint_path": None,
        "prediction_paths": {},
        "test_protocol_frozen": False,
        "status": "running",
        "status_detail": None,
    }


def synthetic_checkpoint(task):
    return {
        "schema_version": SCHEMA_VERSION,
        "task": task,
        "architecture": "synthetic",
        "class_mapping": get_class_mapping(task),
        "state_dict_path": "checkpoint/model.pt",
        "state_dict_sha256": "c" * 64,
        "input_resolution": [224, 224],
        "preprocessing_config": {"name": "synthetic"},
        "training_seed": 42,
        "best_epoch": 1,
        "validation_metric": {"name": "macro_f1", "value": 0.5},
        "dataset_version": "synthetic-v1",
        "split_manifest_hash": "a" * 64,
        "git_commit": "b" * 40,
        "experiment_config": {"synthetic": True},
    }
