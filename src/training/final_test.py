"""Freeze completed K3 checkpoints and produce test predictions after protocol approval."""

import argparse
import json
import math
import os
import platform
import random
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from statistics import mean, stdev
from zipfile import ZipFile

import torch
import torchvision
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, precision_recall_fscore_support

from src.common._validation import file_sha256
from src.common.artifacts import validate_run_outputs
from src.common.constants import TASKS, get_class_names
from src.common.manifest import load_manifest, validate_manifest_files
from src.common.paths import resolve_under_root
from src.common.predictions import load_predictions, match_predictions, save_predictions
from src.data.k1.export_manifests import export_task_manifests
from src.data.k1.torch_dataset import TorchFruitDataset, make_torch_loader
from src.models.efficientnet import load_checkpoint, make_preprocessing
from src.training.final import final_plan, run_key, verified_result
from src.training.pilot import MANIFEST_HASHES, evaluate, write_json
from src.training.prepare_pilot_data import IMAGE_PREFIX, SOURCE_HASH, SOURCE_MANIFEST, ZIP_HASH


def test_metrics(records, task: str) -> dict:
    """Compute K3's own audit metrics for K4 from central-order test predictions."""
    if not records or any(row.task != task or row.split != "test" for row in records):
        raise ValueError("Test metrics require predictions from exactly one task's test split")
    names = get_class_names(task)
    labels = list(range(len(names)))
    y_true = [row.y_true for row in records]
    y_pred = [row.y_pred for row in records]
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0,
    )
    qwk = float(cohen_kappa_score(y_true, y_pred, labels=labels, weights="quadratic"))
    return {
        "sample_count": len(records),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1.mean()),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "precision": {name: float(precision[i]) for i, name in enumerate(names)},
        "recall": {name: float(recall[i]) for i, name in enumerate(names)},
        "f1": {name: float(f1[i]) for i, name in enumerate(names)},
        "support": {name: int(support[i]) for i, name in enumerate(names)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "quadratic_weighted_kappa": qwk if math.isfinite(qwk) else None,
    }


def run_path(results_root: Path, entry: dict) -> Path:
    return resolve_under_root(results_root, f"{entry['task']}/efficientnet_b0/{entry['run_id']}")


def reference_models(entries: list[dict]) -> dict:
    """Choose both 224px XAI reference checkpoint IDs before opening test images."""
    return {
        task: min(
            (entry for entry in entries if entry["task"] == task and entry["resolution"] == 224),
            key=lambda entry: (-entry["validation_macro_f1"], entry["seed"]),
        )["run_id"]
        for task in TASKS
    }


def select_xai_samples(data_roots: dict[str, Path], sample_seed: int, samples_per_class: int) -> dict:
    """Select class-stratified IDs from frozen manifest metadata before inference."""
    if type(sample_seed) is not int or type(samples_per_class) is not int or samples_per_class <= 0:
        raise ValueError("Invalid XAI sampling policy")
    result = {}
    for task in TASKS:
        rng = random.Random(sample_seed)
        records = load_manifest(data_roots[task] / "splits" / f"{task}.csv")
        result[task] = {}
        for name in get_class_names(task):
            candidates = sorted(row.sample_id for row in records if row.split == "test" and row.class_name == name)
            result[task][name] = sorted(rng.sample(candidates, samples_per_class))
    return result


def build_freeze_plan(results_root: Path, data_roots: dict[str, Path]) -> dict:
    """Verify all 12 training runs and record immutable artifact hashes using validation only."""
    summary = json.loads((results_root / "k3_final_training_summary.json").read_text())
    plan = {run_key(config, seed): config for config, seed in final_plan()}
    rows = summary["runs"]
    if (
        summary["phase"] != "final" or summary["split"] != "val"
        or summary["expected_count"] != len(plan) or summary["completed_count"] != len(plan)
        or len(rows) != len(plan)
        or {(row["task"], row["resolution"], row["seed"]) for row in rows} != set(plan)
        or len({row["run_id"] for row in rows}) != len(plan)
    ):
        raise ValueError("Final training summary does not contain the complete, distinct 12-run plan")
    entries = []
    for row in rows:
        path = run_path(results_root, row)
        run = json.loads((path / "run.json").read_text())
        config = plan[(row["task"], row["resolution"], row["seed"])]
        checked = verified_result(path, config, row["seed"], summary["git_commit"],
                                  data_roots[row["task"]], torch.device(run["hardware"]["device"]))
        if checked != row:
            raise ValueError(f"Run differs from the completed validation summary: {row['run_id']}")
        checkpoint = json.loads((path / "checkpoint/metadata.json").read_text())
        entries.append({
            "task": row["task"], "resolution": row["resolution"], "seed": row["seed"],
            "run_id": row["run_id"], "best_epoch": row["best_epoch"], "validation_macro_f1": row["macro_f1"],
            "dataset_version": run["dataset_version"], "split_manifest_hash": run["split_manifest_hash"],
            "checkpoint_sha256": checkpoint["state_dict_sha256"],
            "checkpoint_metadata_sha256": file_sha256(path / "checkpoint/metadata.json"),
            "config_sha256": file_sha256(path / "config.yaml"),
            "validation_predictions_sha256": file_sha256(path / "predictions_val.csv"),
        })
    return {
        "training_commit": summary["git_commit"], "dataset_version": "k1-candidate-v1",
        "manifest_hashes": MANIFEST_HASHES,
        "checkpoint_selection_metric": "validation_macro_f1",
        "runs": entries, "xai_reference_models": reference_models(entries),
    }


def freeze_final_runs(results_root: Path, data_roots: dict[str, Path], protocol_record: Path) -> Path:
    """Mark every run frozen only after a documented team-approved evaluation protocol."""
    approval = json.loads(protocol_record.read_text())
    if approval.get("approved") is not True or not approval.get("approval_note") or not approval.get("xai_protocol"):
        raise ValueError("A documented team-approved XAI/evaluation protocol is required before test inference")
    target = results_root / "k3_test_freeze.json"
    if target.exists():
        raise FileExistsError("A freeze record already exists; use the evaluate command to resume")
    freeze = build_freeze_plan(results_root, data_roots)
    freeze["protocol_record_sha256"] = file_sha256(protocol_record)
    freeze["protocol"] = approval
    sampling = approval["xai_protocol"]
    freeze["xai_sample_ids"] = select_xai_samples(
        data_roots, sampling["sample_seed"], sampling["samples_per_class"],
    )
    write_json(target, freeze)
    for entry in freeze["runs"]:
        path = run_path(results_root, entry)
        run = json.loads((path / "run.json").read_text())
        run["test_protocol_frozen"] = True
        write_json(path / "run.json", run)
    return target


def verify_frozen_run(results_root: Path, freeze: dict, entry: dict) -> tuple[Path, dict]:
    path = run_path(results_root, entry)
    run = json.loads((path / "run.json").read_text())
    checkpoint = json.loads((path / "checkpoint/metadata.json").read_text())
    for field in ("task", "seed", "run_id", "dataset_version", "split_manifest_hash"):
        if run[field] != entry[field]:
            raise ValueError(f"Frozen run {field} changed: {path.name}")
    if (
        run["status"] != "completed" or run["config"]["phase"] != "final"
        or run["git_commit"] != freeze["training_commit"] or run["input_resolution"] != [entry["resolution"]] * 2
        or run["config"] != checkpoint["experiment_config"]
        or checkpoint["best_epoch"] != entry["best_epoch"]
        or checkpoint["validation_metric"]["value"] != entry["validation_macro_f1"]
        or checkpoint["state_dict_sha256"] != entry["checkpoint_sha256"]
        or file_sha256(path / "checkpoint/metadata.json") != entry["checkpoint_metadata_sha256"]
        or file_sha256(path / "config.yaml") != entry["config_sha256"]
        or file_sha256(path / "predictions_val.csv") != entry["validation_predictions_sha256"]
    ):
        raise ValueError(f"Frozen checkpoint or validation artifacts changed: {path.name}")
    validate_run_outputs(run, path)
    return path, run


def prepare_test_data(archive: Path, data_root: Path) -> None:
    """Extract only approved test images into a new, separate working data root."""
    if data_root.exists():
        raise FileExistsError(f"Use a new test data root: {data_root}")
    if file_sha256(archive) != ZIP_HASH:
        raise ValueError("Release ZIP SHA-256 mismatch")
    with tempfile.TemporaryDirectory(dir=data_root.parent) as temp:
        staging = Path(temp) / "data"
        staging.mkdir()
        with ZipFile(archive) as package:
            source_manifest = staging / "source_manifest.csv"
            source_manifest.write_bytes(package.read(SOURCE_MANIFEST))
            export_task_manifests(source_manifest, staging / "splits", expected_sha256=SOURCE_HASH)
            for task, expected_hash in MANIFEST_HASHES.items():
                manifest = staging / "splits" / f"{task}.csv"
                if file_sha256(manifest) != expected_hash:
                    raise ValueError(f"Approved {task} manifest mismatch")
                records = [row for row in load_manifest(manifest) if row.split == "test"]
                for row in records:
                    target = resolve_under_root(staging, row.relative_path)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with package.open(IMAGE_PREFIX + row.relative_path) as source, target.open("wb") as output:
                        shutil.copyfileobj(source, output)
                validate_manifest_files(records, staging, verify_hashes=True)
        staging.rename(data_root)


def evaluate_frozen_run(path: Path, run: dict, manifest: Path, data_root: Path,
                        device: torch.device) -> dict:
    """Publish test predictions once; retries verify and reuse existing predictions."""
    if not run["test_protocol_frozen"]:
        raise ValueError("Test protocol must be frozen before evaluating the run")
    task = run["task"]
    manifest_rows = load_manifest(manifest)
    predictions_path = path / "predictions_test.csv"
    metrics_path = path / "metrics_test.json"
    if predictions_path.exists():
        predictions = load_predictions(predictions_path)
    else:
        if run["test_metrics"] is not None or "test" in run["prediction_paths"]:
            raise ValueError("Run claims test output but its prediction file is missing")
        model, checkpoint = load_checkpoint(path)
        dataset = TorchFruitDataset(
            manifest, data_root, task=task, split="test",
            image_transform=make_preprocessing(checkpoint["preprocessing_config"]), seed=run["seed"],
        )
        loader = make_torch_loader(dataset, batch_size=run["config"]["training"]["batch_size"],
                                   shuffle=False, seed=run["seed"])
        _, predictions = evaluate(model.to(device), loader, device, task, split="test")
        match_predictions(manifest_rows, predictions, task=task, split="test")
        save_predictions(predictions_path, predictions)
    match_predictions(manifest_rows, predictions, task=task, split="test")
    metrics = test_metrics(predictions, task)
    if metrics_path.exists() and json.loads(metrics_path.read_text()) != metrics:
        raise ValueError("Stored test metrics disagree with frozen predictions")
    if run["test_metrics"] is not None and run["test_metrics"] != metrics:
        raise ValueError("Run metadata test metrics disagree with frozen predictions")
    write_json(metrics_path, metrics)
    run["test_metrics"] = metrics
    run["prediction_paths"]["test"] = "predictions_test.csv"
    validate_run_outputs(run, path)
    write_json(path / "run.json", run)
    return metrics


def run_test_suite(results_root: Path, archive: Path, data_root: Path, device: torch.device) -> dict:
    freeze_path = results_root / "k3_test_freeze.json"
    freeze = json.loads(freeze_path.read_text())
    if freeze["protocol"].get("approved") is not True:
        raise ValueError("Test protocol has not been approved")
    plan = {run_key(config, seed) for config, seed in final_plan()}
    entries = freeze["runs"]
    if (freeze["manifest_hashes"] != MANIFEST_HASHES or freeze["dataset_version"] != "k1-candidate-v1"
            or len(entries) != len(plan) or len({r["run_id"] for r in entries}) != len(plan)
            or {(r["task"], r["resolution"], r["seed"]) for r in entries} != plan):
        raise ValueError("Freeze record does not contain the complete final plan")
    # Validate every checkpoint before opening the held-out image files.
    verified = [verify_frozen_run(results_root, freeze, entry) for entry in entries]
    if not all(run["test_protocol_frozen"] for _, run in verified):
        # Recover a partially written freeze flag from the already verified, approved record.
        for path, run in verified:
            run["test_protocol_frozen"] = True
            write_json(path / "run.json", run)
    if not data_root.exists():
        prepare_test_data(archive, data_root)
    manifests = {}
    for task, expected_hash in MANIFEST_HASHES.items():
        manifest = data_root / "splits" / f"{task}.csv"
        if file_sha256(manifest) != expected_hash:
            raise ValueError(f"Frozen {task} manifest mismatch")
        validate_manifest_files([row for row in load_manifest(manifest) if row.split == "test"], data_root)
        manifests[task] = manifest
    rows = []
    for index, (path, run) in enumerate(verified, 1):
        started = time.monotonic()
        metrics = evaluate_frozen_run(path, run, manifests[run["task"]], data_root, device)
        rows.append({
            "task": run["task"], "resolution": run["input_resolution"][0], "seed": run["seed"],
            "run_id": run["run_id"], "metrics": metrics,
        })
        print(f"[{index}/{len(verified)}] {run['task']} {run['input_resolution'][0]}px seed={run['seed']} "
              f"test_macro_f1={metrics['macro_f1']:.4f}, accuracy={metrics['accuracy']:.4f}, "
              f"n={metrics['sample_count']} ({time.monotonic() - started:.2f}s)", flush=True)
    groups = []
    for task, size in dict.fromkeys((row["task"], row["resolution"]) for row in rows):
        members = [row["metrics"] for row in rows if (row["task"], row["resolution"]) == (task, size)]
        group = {"task": task, "resolution": size, "n": len(members)}
        for metric in ("macro_f1", "accuracy", "macro_precision", "macro_recall", "quadratic_weighted_kappa"):
            values = [m[metric] for m in members if m[metric] is not None]
            group[f"{metric}_mean"] = mean(values) if values else None
            group[f"{metric}_std"] = stdev(values) if len(values) > 1 else None
        groups.append(group)
    summary = {
        "split": "test", "freeze_sha256": file_sha256(freeze_path), "completed_count": len(rows),
        "evaluation_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "evaluation_device": str(device), "python_version": platform.python_version(),
        "torch_version": str(torch.__version__), "torchvision_version": str(torchvision.__version__),
        "runs": rows, "groups": groups,
    }
    write_json(results_root / "k3_final_test_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze")
    freeze.add_argument("--results-root", type=Path, required=True)
    freeze.add_argument("--quality-data-root", type=Path, required=True)
    freeze.add_argument("--ripeness-data-root", type=Path, required=True)
    freeze.add_argument("--protocol-record", type=Path, required=True)
    test = commands.add_parser("evaluate")
    test.add_argument("--results-root", type=Path, required=True)
    test.add_argument("--archive", type=Path, required=True)
    test.add_argument("--test-data-root", type=Path, required=True)
    test.add_argument("--device", choices=["cuda", "mps", "cpu"], default="cuda")
    args = parser.parse_args()
    lock_path = args.results_root / ".k3-final-test.lock"
    with lock_path.open("x") as lock:
        lock.write(str(os.getpid()))
    try:
        if args.command == "freeze":
            print(freeze_final_runs(args.results_root, {"quality": args.quality_data_root,
                                                          "ripeness": args.ripeness_data_root}, args.protocol_record))
            return
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA unavailable")
        if device.type == "mps" and not torch.backends.mps.is_available():
            parser.error("MPS unavailable")
        run_test_suite(args.results_root, args.archive, args.test_data_root, device)
    finally:
        lock_path.unlink()


if __name__ == "__main__":
    main()
