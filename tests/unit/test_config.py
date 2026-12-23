from pathlib import Path

import pytest

from src.common.config import load_config, validate_config, validate_training_config

_CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


@pytest.fixture
def settings():
    return {
        "task": "quality",
        "dataset_version": None,
        "data_root": "data",
        "manifest_path": "manifests/quality.csv",
        "output_root": "results",
        "model_architecture": "efficientnet_b0",
        "input_resolution": 224,
        "split_seed": 42,
        "training_seeds": [42, 123, 3407],
        "selection_metric": "macro_f1",
        "max_training_duration_seconds": 14400,
        "training": dict.fromkeys((
            "learning_rate", "batch_size", "epochs", "optimizer", "early_stopping",
            "freeze_policy", "augmentation", "preprocessing",
        )),
    }


def test_yaml_plans():
    pytest.importorskip("yaml")
    for name, task in (("ripeness", "ripeness"), ("quality", "quality"), ("ablation", "quality")):
        config = load_config(_CONFIG_DIR / f"{name}.yaml")
        assert config["task"] == task and config["input_resolution"] == 224
        assert config["dataset_version"] == "k1-candidate-v1"
        if name == "ablation":
            assert config["ablation_resolutions"] == [128, 224, 384]


def test_unsafe_yaml_is_rejected(tmp_path):
    pytest.importorskip("yaml")
    path = tmp_path / "unsafe.yaml"
    path.write_text("!!python/name:builtins.print", encoding="utf-8")
    with pytest.raises(ValueError, match="unsafe YAML"):
        load_config(path)


@pytest.mark.parametrize(("field", "value", "message"), [
    ("task", "banana", "Unknown task"),
    ("class_mapping", {"Class_A": 1, "Class_B": 0, "Defect": 2}, "class_mapping"),
    ("class_mapping", {"Class_A": False, "Class_B": 1, "Defect": 2}, "class_mapping"),
    ("input_resolution", 256, "input_resolution"),
    ("input_resolution", 128, "input_resolution"),
    ("split_seed", 43, "split_seed"),
    ("training_seeds", [42, 123, 99], "training_seeds"),
    ("selection_metric", "accuracy", "selection_metric"),
    ("max_training_duration_seconds", 14401, "max_training_duration_seconds"),
    ("model_architecture", "another", "model_architecture"),
    ("manifest_path", "../manifest.csv", "Unsafe relative path"),
])
def test_reject_invalid_values(settings, field, value, message):
    settings[field] = value
    with pytest.raises(ValueError, match=message):
        validate_config(settings)


def test_ablation_is_only_quality(settings):
    settings.update(ablation_resolutions=[128, 224, 384], input_resolution=384)
    validate_config(settings)
    settings["task"] = "ripeness"
    with pytest.raises(ValueError, match="only for quality"):
        validate_config(settings)


def test_pending_and_resolved_training(settings):
    validate_config(settings)
    with pytest.raises(ValueError, match="dataset_version.*learning_rate"):
        validate_training_config(settings)
    settings["dataset_version"] = "synthetic"
    settings["training"].update(
        learning_rate=0.01,
        batch_size=2,
        epochs=1,
        optimizer={"name": "synthetic"},
        early_stopping={"enabled": False},
        freeze_policy={"enabled": False},
        augmentation={"enabled": False},
        preprocessing={"name": "synthetic"},
    )
    validate_training_config(settings)
    settings["training"]["epochs"] = True
    with pytest.raises(ValueError, match="positive integer"):
        validate_training_config(settings)
