from dataclasses import replace
from pathlib import Path

import pytest

from src.common.manifest import get_split_records
from src.common.predictions import (
    load_predictions,
    match_predictions,
    save_predictions,
    validate_predictions,
)
from tests.fixtures.synthetic import make_manifest, synthetic_predictions


@pytest.fixture
def prediction_rows(manifest_rows):
    return synthetic_predictions(get_split_records(manifest_rows, "ripeness", "test"))


@pytest.mark.parametrize(("task", "count"), [("ripeness", 4), ("quality", 3)])
def test_prediction_csv_round_trip(tmp_path, task, count):
    rows = make_manifest(tmp_path, task)
    predictions = synthetic_predictions(get_split_records(rows, task, "test"))
    path = tmp_path / "predictions.csv"
    save_predictions(path, predictions)
    payload = path.read_bytes()
    columns = payload.splitlines()[0].decode().split(",")
    assert columns == [
        "sample_id", "task", "split", "y_true", "y_pred", "confidence",
        *[f"prob_{index}" for index in range(count)],
    ]
    assert b"\r" not in payload
    assert load_predictions(path) == predictions


@pytest.mark.parametrize(("changes", "message"), [
    ({"probabilities": (1.0, 0.0, 0.0)}, "wrong number"),
    ({"probabilities": (0.9, 0.0, 0.0, 0.0)}, "probability sum"),
    ({"probabilities": (float("nan"), 0.0, 0.0, 0.0)}, "finite"),
    ({"probabilities": (float("inf"), 0.0, 0.0, 0.0)}, "finite"),
    ({"probabilities": (1.1, -0.1, 0.0, 0.0)}, "within"),
    ({"confidence": 0.9}, "confidence"),
    ({"confidence": float("nan")}, "confidence"),
    ({"y_true": -1}, "class index"),
    ({"y_pred": 4}, "class index"),
    ({"sample_id": "ripeness-test-1"}, "Duplicate sample_id"),
])
def test_bad_predictions(prediction_rows, changes, message):
    prediction_rows[0] = replace(prediction_rows[0], **changes)
    with pytest.raises(ValueError, match=message):
        validate_predictions(prediction_rows)


def test_tie_break_and_tolerance(prediction_rows):
    row = replace(prediction_rows[0], probabilities=(0.5, 0.5, 0.0, 0.0), confidence=0.5)
    validate_predictions([row])
    with pytest.raises(ValueError, match="first-index ties"):
        validate_predictions([replace(row, y_pred=1)])
    validate_predictions([replace(
        row, probabilities=(0.5000005, 0.5, 0.0, 0.0), confidence=0.5000005,
    )])


def test_header_probability_order(tmp_path, prediction_rows):
    path = tmp_path / "predictions.csv"
    save_predictions(path, prediction_rows)
    path.write_bytes(path.read_bytes().replace(b"prob_0,prob_1", b"prob_1,prob_0", 1))
    with pytest.raises(ValueError, match="column order"):
        load_predictions(path)


def test_replace_error_preserves_published_predictions(tmp_path, prediction_rows, monkeypatch):
    path = tmp_path / "predictions.csv"
    save_predictions(path, prediction_rows)
    published = path.read_bytes()

    def reject_replace(self, target):
        raise PermissionError("synthetic publish failure")

    monkeypatch.setattr(Path, "replace", reject_replace)
    with pytest.raises(PermissionError, match="publish failure"):
        save_predictions(path, reversed(prediction_rows), overwrite=True)
    assert path.read_bytes() == published
    assert list(tmp_path.glob("*.tmp")) == []


def test_prediction_file_requires_explicit_replace(tmp_path, prediction_rows):
    path = tmp_path / "predictions.csv"
    save_predictions(path, prediction_rows)
    published = path.read_bytes()
    with pytest.raises(FileExistsError):
        save_predictions(path, reversed(prediction_rows))
    assert path.read_bytes() == published


@pytest.mark.parametrize(("case", "message"), [
    ("wrong_label", "y_true"),
    ("wrong_task", "task, split"),
    ("wrong_split", "task, split"),
    ("missing", "Missing predictions"),
    ("extra", "Unexpected predictions"),
])
def test_manifest_matching(manifest_rows, prediction_rows, case, message):
    if case == "wrong_label":
        prediction_rows[0] = replace(prediction_rows[0], y_true=1)
    elif case == "wrong_task":
        prediction_rows = [
            replace(row, task="quality", y_true=0, y_pred=0, probabilities=(1.0, 0.0, 0.0))
            for row in prediction_rows
        ]
    elif case == "wrong_split":
        prediction_rows = [replace(row, split="val") for row in prediction_rows]
    elif case == "missing":
        prediction_rows.pop()
    else:
        prediction_rows.append(replace(prediction_rows[0], sample_id="extra"))
    with pytest.raises(ValueError, match=message):
        match_predictions(manifest_rows, prediction_rows, task="ripeness", split="test")
