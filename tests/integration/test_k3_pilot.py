import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("sklearn")

from src.common.artifacts import validate_run_outputs
from src.common.manifest import calculate_manifest_hash
from src.common.predictions import load_predictions
from src.models.efficientnet import create_model, load_checkpoint
from src.training.pilot import run_pilot
from tests.fixtures.synthetic import make_manifest, write_manifest


def test_efficientnet_task_heads():
    for task, count in (("ripeness", 4), ("quality", 3)):
        model = create_model(task, pretrained=False)
        assert model.classifier[1].out_features == count


def test_pilot_synthetic_train_val_checkpoint(tmp_path):
    data = tmp_path / "data"
    manifest = data / "splits/quality.csv"
    manifest.parent.mkdir(parents=True)
    records = make_manifest(data, "quality")
    write_manifest(manifest, records)
    # The pipeline must not even need the test images on disk.
    for row in records:
        if row.split == "test":
            (data / row.relative_path).unlink()
    torch.set_num_threads(2)
    run_dir = run_pilot(
        data, tmp_path / "results", torch.device("cpu"),
        expected_hash=calculate_manifest_hash(manifest), pretrained=False,
    )
    run = json.loads((run_dir / "run.json").read_text())
    validate_run_outputs(run, run_dir)
    assert run["status"] == "completed"
    assert run["test_metrics"] is None
    assert run["prediction_paths"] == {"val": "predictions_val.csv"}
    assert len(load_predictions(run_dir / "predictions_val.csv")) == 3
    _, checkpoint = load_checkpoint(run_dir)
    assert checkpoint["best_epoch"] in (1, 2)
    assert json.loads((run_dir / "metrics.json").read_text())["checkpoint_reload_verified"]
