import json
from copy import deepcopy

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("sklearn")

from src.common.artifacts import validate_run_outputs
from src.common.manifest import calculate_manifest_hash
from src.common.predictions import load_predictions, match_predictions
from src.common.schemas import PredictionRecord
from src.training.final import final_plan
from src.training.final_test import evaluate_frozen_run, freeze_final_runs, reference_models, select_xai_samples
from src.training.final_test import test_metrics as calculate_test_metrics
from src.training.pilot import run_training
from tests.fixtures.synthetic import make_manifest, write_manifest


def test_test_metrics_use_all_central_classes():
    rows = [
        PredictionRecord("a", "quality", "test", 0, 0, 1.0, (1.0, 0.0, 0.0)),
        PredictionRecord("b", "quality", "test", 1, 0, 1.0, (1.0, 0.0, 0.0)),
        PredictionRecord("c", "quality", "test", 2, 2, 1.0, (0.0, 0.0, 1.0)),
    ]
    metrics = calculate_test_metrics(rows, "quality")
    assert metrics["accuracy"] == pytest.approx(2 / 3)
    assert metrics["macro_f1"] == pytest.approx(5 / 9)
    assert metrics["recall"] == {"Class_A": 1.0, "Class_B": 0.0, "Defect": 1.0}
    assert metrics["confusion_matrix"] == [[1, 0, 0], [1, 0, 0], [0, 0, 1]]


def test_xai_reference_selection_uses_validation_and_reference_resolution():
    entries = [
        dict(task="quality", resolution=224, seed=123, validation_macro_f1=0.9, run_id="q123"),
        dict(task="quality", resolution=224, seed=42, validation_macro_f1=0.9, run_id="q42"),
        dict(task="quality", resolution=128, seed=42, validation_macro_f1=1.0, run_id="q128"),
        dict(task="ripeness", resolution=224, seed=42, validation_macro_f1=0.8, run_id="r42"),
        dict(task="ripeness", resolution=224, seed=123, validation_macro_f1=0.85, run_id="r123"),
    ]
    assert reference_models(entries) == {"ripeness": "r123", "quality": "q42"}


def test_freeze_blocks_missing_protocol_approval(tmp_path):
    protocol = tmp_path / "protocol.json"
    protocol.write_text(json.dumps({"approved": False}))
    with pytest.raises(ValueError, match="approved"):
        freeze_final_runs(tmp_path, {}, protocol)
    assert not (tmp_path / "k3_test_freeze.json").exists()


def test_xai_sampling_is_deterministic_metadata_only(tmp_path):
    roots = {}
    for task in ("quality", "ripeness"):
        root = tmp_path / task
        manifest = root / "splits" / f"{task}.csv"
        manifest.parent.mkdir(parents=True)
        records = make_manifest(root, task)
        write_manifest(manifest, records)
        for row in records:
            (root / row.relative_path).unlink()
        roots[task] = root
    selected = select_xai_samples(roots, 42, 1)
    assert selected == select_xai_samples(roots, 42, 1)
    assert all("-test-" in sample_id for task in selected.values()
               for ids in task.values() for sample_id in ids)


def test_synthetic_final_test_requires_freeze_and_preserves_artifacts(tmp_path):
    config = deepcopy(next(config for config, _ in final_plan() if config["task"] == "quality"))
    config["training"]["epochs"] = 1
    data = tmp_path / "data"
    manifest = data / "splits/quality.csv"
    manifest.parent.mkdir(parents=True)
    records = make_manifest(data, "quality")
    write_manifest(manifest, records)
    torch.set_num_threads(2)
    run_dir = run_training(config, data, tmp_path / "results", torch.device("cpu"),
                           seed=42, phase="final", expected_hash=calculate_manifest_hash(manifest), pretrained=False)
    run = json.loads((run_dir / "run.json").read_text())
    checkpoint_before = (run_dir / "checkpoint/model.pt").read_bytes()
    val_before = (run_dir / "predictions_val.csv").read_bytes()
    with pytest.raises(ValueError, match="frozen"):
        evaluate_frozen_run(run_dir, run, manifest, data, torch.device("cpu"))
    assert not (run_dir / "predictions_test.csv").exists()
    run["test_protocol_frozen"] = True
    metrics = evaluate_frozen_run(run_dir, run, manifest, data, torch.device("cpu"))
    original_test = (run_dir / "predictions_test.csv").read_bytes()
    run = json.loads((run_dir / "run.json").read_text())
    assert evaluate_frozen_run(run_dir, run, manifest, data, torch.device("cpu")) == metrics
    assert run["test_protocol_frozen"] and run["test_metrics"] == metrics
    assert run["prediction_paths"] == {"val": "predictions_val.csv", "test": "predictions_test.csv"}
    assert (run_dir / "predictions_test.csv").read_bytes() == original_test
    assert (run_dir / "predictions_val.csv").read_bytes() == val_before
    assert (run_dir / "checkpoint/model.pt").read_bytes() == checkpoint_before
    match_predictions(records, load_predictions(run_dir / "predictions_test.csv"), task="quality", split="test")
    validate_run_outputs(run, run_dir)
