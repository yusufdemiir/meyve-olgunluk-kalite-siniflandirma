import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("sklearn")

from src.common.artifacts import validate_run_outputs
from src.common.config import load_config, validate_training_config
from src.common.manifest import calculate_manifest_hash
from src.common.predictions import load_predictions
from src.models.efficientnet import create_model, enter_pilot_train_mode, freeze_early_features, load_checkpoint
from src.training.pilot import balanced_class_weights, pilot_config, run_pilot
from tests.fixtures.synthetic import make_manifest, write_manifest


def test_efficientnet_task_heads():
    for task, count in (("ripeness", 4), ("quality", 3)):
        model = create_model(task, pretrained=False)
        assert model.classifier[1].out_features == count


@pytest.mark.parametrize(("task", "count", "weighted", "seed"), [
    ("quality", 3, False, 42),
    ("ripeness", 4, False, 42),
    ("ripeness", 4, True, 123),
])
def test_pilot_synthetic_train_val_checkpoint(tmp_path, task, count, weighted, seed):
    data = tmp_path / "data"
    manifest = data / "splits" / f"{task}.csv"
    manifest.parent.mkdir(parents=True)
    records = make_manifest(data, task)
    write_manifest(manifest, records)
    # The pipeline must not even need the test images on disk.
    for row in records:
        if row.split == "test":
            (data / row.relative_path).unlink()
    torch.set_num_threads(2)
    run_dir = run_pilot(
        data, tmp_path / "results", torch.device("cpu"),
        task=task, seed=seed, class_weighting=weighted,
        expected_hash=calculate_manifest_hash(manifest), pretrained=False,
    )
    run = json.loads((run_dir / "run.json").read_text())
    validate_run_outputs(run, run_dir)
    assert run["status"] == "completed"
    assert run["test_metrics"] is None
    assert run["prediction_paths"] == {"val": "predictions_val.csv"}
    assert run["seed"] == seed
    assert run["config"]["training_loss"]["class_weights"] == ([1.0] * count if weighted else None)
    assert len(load_predictions(run_dir / "predictions_val.csv")) == count
    _, checkpoint = load_checkpoint(run_dir)
    assert checkpoint["best_epoch"] in (1, 2)
    assert checkpoint["training_seed"] == seed
    assert json.loads((run_dir / "metrics.json").read_text())["checkpoint_reload_verified"]


def test_deeper_pilot_freeze_and_train_mode():
    model = create_model("quality", pretrained=False)
    freeze_early_features(model, 2)
    enter_pilot_train_mode(model, 2)
    assert not any(p.requires_grad for p in model.features[:-2].parameters())
    assert all(p.requires_grad for p in model.features[-2:].parameters())
    assert all(p.requires_grad for p in model.classifier.parameters())
    assert all(not block.training for block in model.features[:-2])
    assert all(block.training for block in model.features[-2:])


def test_epoch_limit_changes_only_the_epoch_budget():
    original = pilot_config("quality", "reference")
    extended = pilot_config("quality", "reference", epochs=10)
    original["training"]["epochs"] = 10
    assert original == extended
    with pytest.raises(ValueError):
        pilot_config("quality", "reference", epochs=0)


def test_balanced_class_weights_fit_train_only(tmp_path):
    records = make_manifest(tmp_path, "ripeness")
    train = [row for row in records if row.split == "train"]
    train.append(train[0])
    weights = balanced_class_weights(train, "ripeness")
    assert weights == pytest.approx([0.625, 1.25, 1.25, 1.25])
    with pytest.raises(ValueError):
        balanced_class_weights(records, "ripeness")


def test_four_feature_blocks_profile():
    config = pilot_config("ripeness", "deep4")
    assert config["training"]["freeze_policy"]["last_feature_blocks"] == 4
    assert config["training"]["learning_rate"] == pilot_config("ripeness", "reference")["training"]["learning_rate"]


def test_final_training_plans_preserve_measured_settings():
    from pathlib import Path

    config_dir = Path(__file__).resolve().parents[2] / "configs"
    quality = load_config(config_dir / "quality.yaml")
    ripeness = load_config(config_dir / "ripeness.yaml")
    ablation = load_config(config_dir / "ablation.yaml")
    for config in (quality, ripeness, ablation):
        validate_training_config(config)
    assert quality["training"] == pilot_config("quality", "reference", epochs=10)["training"]
    assert ripeness["training"] == pilot_config("ripeness", "deeper", epochs=10)["training"]
    assert ablation["training"] == quality["training"]
    assert ablation["ablation_resolutions"] == [128, 224, 384]
