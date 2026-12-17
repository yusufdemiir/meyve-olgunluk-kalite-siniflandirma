import json

import pytest

from src.common.artifacts import (
    create_run_directory,
    validate_run_metadata,
    validate_run_outputs,
)
from src.common.manifest import (
    calculate_manifest_hash,
    get_split_records,
    load_manifest,
    validate_manifest,
    validate_manifest_files,
)
from src.common.predictions import load_predictions, match_predictions, save_predictions
from tests.fixtures.metadata import synthetic_run
from tests.fixtures.synthetic import (
    make_manifest,
    synthetic_predictions,
    write_manifest,
)


@pytest.mark.parametrize("task", ["ripeness", "quality"])
def test_contract_flow(tmp_path, task):
    data_root = tmp_path / "data"
    results_root = tmp_path / "results"
    run_dir = create_run_directory(results_root, task=task, model_name="synthetic")
    manifest_path = tmp_path / "frozen.csv"
    write_manifest(manifest_path, make_manifest(data_root, task))
    rows = load_manifest(manifest_path)
    validate_manifest(rows, final=True)
    validate_manifest_files(rows, data_root)
    test_rows = get_split_records(rows, task, "test")
    predictions = synthetic_predictions(test_rows)
    prediction_path = run_dir / "predictions_test.csv"
    save_predictions(prediction_path, reversed(predictions))
    aligned = match_predictions(rows, load_predictions(prediction_path), task=task, split="test")
    assert aligned == list(zip(test_rows, predictions, strict=True))

    frozen_hash = calculate_manifest_hash(manifest_path)
    metadata = synthetic_run(task, frozen_hash)
    # A test fixture exercises the schema without claiming to have trained a model.
    metadata.update(
        status="completed",
        run_id=run_dir.name,
        training_duration_seconds=0,
        test_metrics={"synthetic_correct": sum(row.label == pred.y_pred for row, pred in aligned)},
        prediction_paths={"test": "predictions_test.csv"},
        test_protocol_frozen=True,
    )
    metadata_path = run_dir / "run.json"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    loaded = json.loads(metadata_path.read_text(encoding="utf-8"))
    validate_run_metadata(loaded, expected_task=task, expected_manifest_hash=frozen_hash)
    validate_run_outputs(loaded, run_dir)
