import csv
import hashlib
from types import SimpleNamespace

import joblib
import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from src.baselines.svm_classifier import (
    calibration_folds,
    fit_calibrated_svm,
    load_task_features,
    ordered_probabilities,
)
from src.common.predictions import match_predictions
from src.common.schemas import MANIFEST_COLUMNS, PredictionRecord


@pytest.fixture
def train_data():
    rng = np.random.default_rng(42)
    labels = np.tile(np.arange(3), 10)
    groups = np.repeat(np.arange(10), 3)
    features = (rng.normal(size=(len(labels), 60)) + labels[:, None]).astype(np.float32)
    return features, labels, groups


def test_group_folds_cover_train_without_overlap(train_data):
    _, labels, groups = train_data
    folds, fallback = calibration_folds(labels, groups)
    assert len(folds) == 5 and fallback is None
    np.testing.assert_array_equal(
        np.sort(np.concatenate([calibrate for _, calibrate in folds])), np.arange(len(labels)),
    )
    for fit, calibrate in folds:
        assert not set(groups[fit]) & set(groups[calibrate])
        assert set(labels[fit]) == set(labels[calibrate]) == {0, 1, 2}
    small_folds, reason = calibration_folds(labels[:12], groups[:12])
    assert len(small_folds) == 3 and "fewer than 5 groups" in reason


def test_scaler_fits_only_its_train_rows_and_model_reloads(train_data, tmp_path, monkeypatch):
    x_train, y_train, groups = train_data
    x_val = np.full((3, 60), 5000, dtype=np.float32)
    folds, _ = calibration_folds(y_train, groups)
    original_fit = StandardScaler.fit
    seen = []

    def record_fit(self, x, *args, **kwargs):
        seen.append(x.copy())
        return original_fit(self, x, *args, **kwargs)

    monkeypatch.setattr(StandardScaler, "fit", record_fit)
    model = fit_calibrated_svm(x_train, y_train, folds, kernel="linear", c=1)
    probabilities = ordered_probabilities(model, x_val, task="quality")
    expected = [x_train, *(x_train[fit] for fit, _ in folds)]
    assert len(seen) == len(expected)
    assert sorted(item.tobytes() for item in seen) == sorted(item.tobytes() for item in expected)
    final_scaler = model.calibrated_classifiers_[0].estimator.named_steps["scaler"]
    np.testing.assert_allclose(final_scaler.mean_, x_train.mean(axis=0, dtype=np.float64))
    assert np.isfinite(probabilities).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)

    path = tmp_path / "own_model.joblib"
    joblib.dump(model, path)
    np.testing.assert_array_equal(
        ordered_probabilities(joblib.load(path), x_val, task="quality"), probabilities,
    )


def test_probability_order_comes_from_estimator_classes():
    scores = np.array([[0.2, 0.1, 0.7]])
    model = SimpleNamespace(classes_=np.array([2, 0, 1]), predict_proba=lambda _: scores)
    result = ordered_probabilities(model, np.zeros((1, 60)), task="quality")
    np.testing.assert_array_equal(result, [[0.1, 0.7, 0.2]])
    assert result.argmax(axis=1).item() == 1

    model.classes_ = np.array([0, 1, 1])
    with pytest.raises(ValueError, match="central labels"):
        ordered_probabilities(model, np.zeros((1, 60)), task="quality")


@pytest.fixture
def work5_fixture(tmp_path):
    manifest = tmp_path / "manifest.csv"
    rows = []
    for split in ("train", "val"):
        for label, name in enumerate(("Class_A", "Class_B", "Defect")):
            key = f"{split}-{label}"
            rows.append({
                "sample_id": key, "task": "quality", "dataset_id": "synthetic",
                "relative_path": f"{name}/{key}.jpg", "class_name": name, "label": label,
                "group_id": f"quality_group_{key}", "split": split,
                "sha256": hashlib.sha256(key.encode()).hexdigest(),
            })
    with manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    for split in ("train", "val"):
        selected = [r for r in reversed(rows) if r["split"] == split]
        columns = {key: [r[key] for r in selected]
                   for key in ("sample_id", "task", "split", "label", "group_id")}
        np.savez(
            tmp_path / f"quality_{split}.npz", **columns,
            features=np.ones((3, 60), dtype=np.float32), manifest_sha256=digest, long_side=256,
        )
    return tmp_path, manifest, digest


def test_validation_predictions_match_manifest_and_train_is_separate(work5_fixture):
    root, manifest, digest = work5_fixture
    splits = load_task_features(root, manifest, task="quality", manifest_sha256=digest)
    _, train = splits["train"]
    _, val = splits["val"]
    assert {row.split for row in train} == {"train"}
    assert {row.split for row in val} == {"val"}
    assert not {row.group_id for row in train} & {row.group_id for row in val}
    assert not {row.sample_id for row in train} & {row.sample_id for row in val}
    assert [row.sample_id for row in val] == ["val-2", "val-1", "val-0"]
    predictions = [
        PredictionRecord(row.sample_id, "quality", "val", row.label, row.label, 1.0,
                         tuple(float(i == row.label) for i in range(3)))
        for row in val
    ]
    paired = match_predictions(train + val, predictions, task="quality", split="val")
    assert paired == list(zip(val, predictions, strict=True))


@pytest.mark.parametrize(("key", "value", "message"), [
    ("manifest_sha256", "a" * 64, "manifest hash mismatch"),
    ("split", ["train"] * 3, "Feature split"),
    ("sample_id", ["train-0", "val-1", "val-2"], "Feature IDs"),
    ("label", [0, 1, 2], "Feature label"),
])
def test_feature_metadata_mismatch_stops_before_fit(work5_fixture, key, value, message):
    root, manifest, digest = work5_fixture
    path = root / "quality_val.npz"
    with np.load(path, allow_pickle=False) as archive:
        values = dict(archive)
    values[key] = value
    np.savez(path, **values)
    with pytest.raises(ValueError, match=message):
        load_task_features(root, manifest, task="quality", manifest_sha256=digest)
