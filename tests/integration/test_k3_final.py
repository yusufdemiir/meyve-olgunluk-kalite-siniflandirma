import json
from collections import Counter
from copy import deepcopy

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("sklearn")

from src.common.artifacts import validate_run_outputs
from src.common.constants import TRAINING_SEEDS
from src.common.manifest import calculate_manifest_hash
from src.common.predictions import load_predictions, match_predictions
from src.training.final import final_plan, run_key
from src.training.pilot import run_training
from tests.fixtures.synthetic import make_manifest, write_manifest


def test_final_plan_has_twelve_distinct_runs_and_matching_preprocessing():
    plan = final_plan()
    assert len(plan) == 12
    assert len({run_key(config, seed) for config, seed in plan}) == 12
    assert Counter((config["task"], config["input_resolution"]) for config, _ in plan) == {
        ("ripeness", 224): 3, ("quality", 128): 3, ("quality", 224): 3, ("quality", 384): 3,
    }
    for config, seed in plan:
        assert seed in TRAINING_SEEDS
        assert config["training"]["preprocessing"]["size"] == [config["input_resolution"]] * 2
        assert config["training"]["epochs"] == 10


@pytest.mark.parametrize(("task", "resolution"), [("ripeness", 224), ("quality", 128), ("quality", 384)])
def test_final_training_synthetic_checkpoint_and_validation(tmp_path, task, resolution):
    config = deepcopy(next(config for config, seed in final_plan()
                           if config["task"] == task and config["input_resolution"] == resolution))
    config["training"]["epochs"] = 1
    data = tmp_path / "data"
    manifest = data / "splits" / f"{task}.csv"
    manifest.parent.mkdir(parents=True)
    records = make_manifest(data, task)
    write_manifest(manifest, records)
    for row in records:
        if row.split == "test":
            (data / row.relative_path).unlink()
    torch.set_num_threads(2)
    run_dir = run_training(
        config, data, tmp_path / "results", torch.device("cpu"), seed=42,
        phase="final", expected_hash=calculate_manifest_hash(manifest), pretrained=False,
    )
    metadata = json.loads((run_dir / "run.json").read_text())
    validate_run_outputs(metadata, run_dir)
    assert metadata["status"] == "completed"
    assert metadata["config"]["phase"] == "final"
    assert metadata["model_name"] == "efficientnet_b0"
    assert metadata["input_resolution"] == [resolution, resolution]
    assert metadata["prediction_paths"] == {"val": "predictions_val.csv"}
    assert metadata["test_metrics"] is None and not metadata["test_protocol_frozen"]
    match_predictions(records, load_predictions(run_dir / "predictions_val.csv"), task=task, split="val")
    assert json.loads((run_dir / "metrics.json").read_text())["checkpoint_reload_verified"]
