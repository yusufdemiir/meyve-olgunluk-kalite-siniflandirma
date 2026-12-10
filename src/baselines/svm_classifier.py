"""Train and compare calibrated SVMs using frozen K1 train/validation features."""

import argparse
import csv
import hashlib
import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from warnings import catch_warnings, filterwarnings

import joblib
import numpy as np
import yaml
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.baselines import feature_extraction
from src.common.artifacts import (
    create_run_directory,
    validate_run_metadata,
    validate_run_outputs,
)
from src.common.constants import PROBABILITY_TOLERANCE, TASKS, get_class_names
from src.common.manifest import calculate_manifest_hash, validate_manifest
from src.common.predictions import load_predictions, match_predictions, save_predictions
from src.common.schemas import (
    MANIFEST_COLUMNS,
    SCHEMA_VERSION,
    ManifestRecord,
    PredictionRecord,
)

SEED = 42
SVM_GRID = [(kernel, c) for kernel in ("linear", "rbf") for c in (0.1, 1, 10)]
FEATURE_COUNT = sum(feature_extraction.HSV_BINS) + feature_extraction.LBP_BINS
SELECTION_RULE = "Highest validation macro F1; exact ties prefer linear, then smaller C."


def load_task_features(feature_dir: Path, manifest: Path, *, task: str, manifest_sha256: str):
    """Verify the raw manifest hash and align each NPZ row by its sample ID."""
    if calculate_manifest_hash(manifest) != manifest_sha256:
        raise ValueError("Original manifest SHA-256 does not match the requested revision")
    with manifest.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != MANIFEST_COLUMNS:
            raise ValueError("Unexpected K1 manifest columns")
        selected = [
            row for row in reader
            if row["task"] == task and row["split"] in ("train", "val")
        ]
    raw_groups = {row["sample_id"]: row["group_id"] for row in selected}
    prefix = f"{task}:"
    # Prefixing the whole namespace is injective, including a mixed legacy namespace.
    use_prefix = not all(group.startswith(prefix) for group in raw_groups.values())
    records = [
        ManifestRecord(**{
            **row, "label": int(row["label"]),
            "group_id": prefix + row["group_id"] if use_prefix else row["group_id"],
        })
        for row in selected
    ]
    validate_manifest(records)
    splits = {}
    for split in ("train", "val"):
        expected = {row.sample_id: row for row in records if row.split == split}
        path = feature_dir / f"{task}_{split}.npz"
        with np.load(path, allow_pickle=False) as data:
            if data["manifest_sha256"].item() != manifest_sha256:
                raise ValueError(f"Feature manifest hash mismatch: {path.name}")
            if data["long_side"].item() != feature_extraction.DEFAULT_LONG_SIDE:
                raise ValueError(f"Unexpected Work 5 long side: {path.name}")
            ids = data["sample_id"].tolist()
            if not expected or len(ids) != len(expected) or set(ids) != expected.keys():
                raise ValueError(f"Feature IDs do not match manifest: {path.name}")
            aligned = [expected[sample_id] for sample_id in ids]
            columns = {
                "task": [task] * len(aligned),
                "split": [split] * len(aligned),
                "label": [row.label for row in aligned],
                "group_id": [raw_groups[row.sample_id] for row in aligned],
            }
            for key, expected_column in columns.items():
                if data[key].tolist() != expected_column:
                    raise ValueError(f"Feature {key} does not match manifest: {path.name}")
            features = data["features"]
            if (
                features.shape != (len(aligned), FEATURE_COUNT)
                or features.dtype != np.float32 or not np.isfinite(features).all()
            ):
                raise ValueError(f"Invalid feature matrix: {path.name}")
        splits[split] = (features, aligned)
    return splits


def calibration_folds(labels: np.ndarray, groups: np.ndarray, *, seed: int = SEED):
    """Return checked train-only indices and a reason if five folds are unsuitable."""
    classes = set(labels)
    reasons = []
    for count in (5, 3):
        if any(len(set(groups[labels == label])) < count for label in classes):
            reasons.append(f"{count} folds: a class has fewer than {count} groups")
            continue
        splitter = StratifiedGroupKFold(n_splits=count, shuffle=True, random_state=seed)
        folds = list(splitter.split(np.zeros(len(labels)), labels, groups))
        for index, (fit, calibrate) in enumerate(folds, start=1):
            if set(groups[fit]) & set(groups[calibrate]):
                raise ValueError(f"Group leakage in calibration fold {index}")
            if set(labels[fit]) != classes or set(labels[calibrate]) != classes:
                reasons.append(f"{count} folds: fold {index} lacks class coverage")
                break
        else:
            coverage = np.sort(np.concatenate([calibrate for _, calibrate in folds]))
            if not np.array_equal(coverage, np.arange(len(labels))):
                raise ValueError("Calibration folds do not cover train exactly once")
            return folds, "; ".join(reasons) or None
    raise ValueError("No group-safe calibration folds with class coverage: " + "; ".join(reasons))


def fit_calibrated_svm(features, labels, folds, *, kernel: str, c: float, seed: int = SEED):
    """Fit fold-local pipelines for sigmoid scores and one final pipeline on train."""
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC(kernel=kernel, C=c, probability=False, class_weight=None, random_state=seed)),
    ])
    model = CalibratedClassifierCV(
        estimator=pipeline, method="sigmoid", cv=folds, ensemble=False, n_jobs=1,
    )
    with catch_warnings():
        # sklearn 1.9 warns even for the explicitly disabled libsvm calibration.
        filterwarnings("ignore", message="The `probability` parameter was deprecated in 1.9.*",
                       category=FutureWarning)
        return model.fit(features, labels)


def ordered_probabilities(estimator, features, *, task: str) -> np.ndarray:
    """Map estimator probability columns to the central label order."""
    labels = np.arange(len(get_class_names(task)))
    classes = np.asarray(estimator.classes_)
    if not np.array_equal(np.sort(classes), labels):
        raise ValueError(f"SVM classes do not match central labels for {task}")
    order = [int(np.flatnonzero(classes == label)[0]) for label in labels]
    probabilities = estimator.predict_proba(features)[:, order]
    if (
        probabilities.shape != (len(features), len(labels))
        or not np.isfinite(probabilities).all()
        or np.any((probabilities < 0) | (probabilities > 1))
        or not np.allclose(probabilities.sum(axis=1), 1, rtol=0, atol=PROBABILITY_TOLERANCE)
    ):
        raise ValueError("Invalid SVM probabilities")
    return probabilities


def validation_metrics(y_true, y_pred, *, task: str) -> dict:
    names = get_class_names(task)
    labels = np.arange(len(names))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1.mean()),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "quadratic_weighted_kappa": float(
            cohen_kappa_score(y_true, y_pred, labels=labels, weights="quadratic"),
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "per_class": [
            {"label": i, "class_name": name, "precision": p, "recall": r, "f1": f, "support": n}
            for i, (name, p, r, f, n) in enumerate(zip(
                names, precision.tolist(), recall.tolist(), f1.tolist(), support.tolist(),
                strict=True,
            ))
        ],
    }


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _write_table(path: Path, rows: list[dict]) -> None:
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _plot_confusion(run_dir: Path, matrix: list, task: str) -> None:
    figure = Figure(figsize=(5.8, 4.7), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    ConfusionMatrixDisplay(np.asarray(matrix), display_labels=get_class_names(task)).plot(
        ax=axes, cmap="Blues", colorbar=False, xticks_rotation=25,
    )
    axes.set_title(f"{task} | SVM validation")
    directory = run_dir / "figures"
    directory.mkdir()
    figure.savefig(directory / "confusion_matrix_val.png", dpi=150)


def run_task(feature_dir: Path, manifest: Path, results_root: Path, *, task: str,
             dataset_version: str, manifest_sha256: str) -> Path:
    """Evaluate all six candidates and save one validation-only run for the task."""
    splits = load_task_features(feature_dir, manifest, task=task, manifest_sha256=manifest_sha256)
    x_train, train = splits["train"]
    x_val, val = splits["val"]
    y_train = np.asarray([row.label for row in train])
    y_val = np.asarray([row.label for row in val])
    groups = np.asarray([row.group_id for row in train])
    expected_classes = set(range(len(get_class_names(task))))
    if set(y_train) != expected_classes or set(y_val) != expected_classes:
        raise ValueError(f"{task}: both train and validation must represent every central class")
    folds, fallback = calibration_folds(y_train, groups)
    config = {
        "grid": [{"kernel": kernel, "C": c, "gamma": "scale" if kernel == "rbf" else None}
                 for kernel, c in SVM_GRID],
        "class_weight": None, "probability": False, "seed": SEED,
        "preprocessing": {"scaler": "StandardScaler", "feature_count": FEATURE_COUNT,
                          "long_side": feature_extraction.DEFAULT_LONG_SIDE},
        "calibration": {"method": "sigmoid", "splitter": "StratifiedGroupKFold",
                        "shuffle": True, "ensemble": False, "fold_count": len(folds),
                        "fallback_reason": fallback, "groups_disjoint": True,
                        "all_classes_in_both_sides": True,
                        "fold_sizes": [[len(fit), len(calibrate)] for fit, calibrate in folds]},
        "selection_rule": SELECTION_RULE,
        "zero_division": 0,
        "sample_counts": {"train": len(train), "val": len(val)},
        "features": {
            split: {"filename": f"{task}_{split}.npz", "sha256": hashlib.sha256(
                (feature_dir / f"{task}_{split}.npz").read_bytes(),
            ).hexdigest()}
            for split in splits
        },
        "code_dirty": bool(subprocess.check_output(
            ["git", "--no-optional-locks", "status", "--porcelain"],
        ).strip()),
        "code_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (Path(__file__), Path(feature_extraction.__file__))
        },
    }
    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    run_dir = create_run_directory(results_root, task=task, model_name="svm")
    metadata = {
        "schema_version": SCHEMA_VERSION, "run_id": run_dir.name, "model_name": "svm",
        "task": task, "seed": SEED, "input_resolution": None, "dataset_version": dataset_version,
        "split_manifest_hash": manifest_sha256, "git_commit": git_commit, "config": config,
        "training_duration_seconds": None, "hardware": {"device": "CPU", "arch": platform.machine()},
        "python_version": platform.python_version(),
        "library_versions": {name: version(name) for name in (
            "scikit-learn", "numpy", "joblib", "matplotlib", "PyYAML",
        )},
        "validation_metrics": None, "test_metrics": None, "checkpoint_path": None,
        "prediction_paths": {}, "test_protocol_frozen": False,
        "status": "running", "status_detail": None,
    }
    validate_run_metadata(metadata)
    run_path = run_dir / "run.json"
    _write_json(run_path, metadata)
    try:
        candidates = []
        selected_key = None
        for candidate in config["grid"]:
            start = perf_counter()
            model = fit_calibrated_svm(
                x_train, y_train, folds, kernel=candidate["kernel"], c=candidate["C"],
            )
            fit_seconds = perf_counter() - start
            start = perf_counter()
            probabilities = ordered_probabilities(model, x_val, task=task)
            predict_seconds = perf_counter() - start
            result = {**candidate, "fit_seconds": fit_seconds, "predict_seconds": predict_seconds,
                      **validation_metrics(y_val, probabilities.argmax(axis=1), task=task)}
            candidates.append(result)
            key = (-result["macro_f1"], result["kernel"] != "linear", result["C"])
            if selected_key is None or key < selected_key:
                selected_key, best, best_model, best_probabilities = key, result, model, probabilities

        model_path = run_dir / "model.joblib"
        with model_path.open("xb") as stream:
            joblib.dump(best_model, stream)
        # Only deserialize the model just written into this newly reserved run.
        reloaded = joblib.load(model_path)
        np.testing.assert_array_equal(
            ordered_probabilities(reloaded, x_val, task=task), best_probabilities,
        )
        config["selected"] = {key: best[key] for key in ("kernel", "C", "gamma")}
        config["model_artifact"] = {
            "path": model_path.name, "format": "joblib",
            "sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
            "reload_probabilities_identical": True,
        }
        predictions = []
        for row, scores in zip(val, best_probabilities, strict=True):
            index = int(scores.argmax())
            predictions.append(PredictionRecord(
                row.sample_id, task, "val", row.label, index,
                float(scores[index]), tuple(scores.tolist()),
            ))
        predictions_path = run_dir / "predictions_val.csv"
        save_predictions(predictions_path, predictions)
        match_predictions(train + val, load_predictions(predictions_path), task=task, split="val")

        _write_table(run_dir / "candidates_val.csv", [
            {key: value for key, value in candidate.items() if key not in ("confusion_matrix", "per_class")}
            for candidate in candidates
        ])
        _write_table(run_dir / "class_metrics_val.csv", best["per_class"])
        _plot_confusion(run_dir, best["confusion_matrix"], task)
        _write_json(run_dir / "metrics.json", {"selected": best, "candidates": candidates})
        (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        metadata.update(
            status="completed", training_duration_seconds=sum(row["fit_seconds"] for row in candidates),
            validation_metrics=best, prediction_paths={"val": predictions_path.name},
        )
        validate_run_outputs(metadata, run_dir)
        _write_json(run_path, metadata)
    except (Exception, KeyboardInterrupt) as exc:
        metadata.update(status="failed" if isinstance(exc, Exception) else "interrupted",
                        status_detail=type(exc).__name__)
        _write_json(run_path, metadata)
        raise
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--dataset-version", required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    args = parser.parse_args()
    print(run_task(args.features, args.manifest, args.results_root, task=args.task,
                   dataset_version=args.dataset_version, manifest_sha256=args.manifest_sha256))


if __name__ == "__main__":
    main()
