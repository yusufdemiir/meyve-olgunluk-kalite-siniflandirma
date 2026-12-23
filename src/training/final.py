"""Run the 12 frozen K3 EfficientNet-B0 train/validation experiments."""

import argparse
import csv
import json
import os
import subprocess
from copy import deepcopy
from pathlib import Path
from statistics import mean, stdev

import torch

from src.common.artifacts import validate_run_outputs
from src.common.config import load_config, validate_training_config
from src.common.constants import REFERENCE_ARCHITECTURE
from src.common.manifest import calculate_manifest_hash, load_manifest
from src.common.predictions import load_predictions, match_predictions
from src.models.efficientnet import preprocessing_config
from src.training.pilot import MANIFEST_HASHES, run_training, training_metadata_config, write_json


CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def final_plan(config_dir: Path = CONFIG_DIR) -> list[tuple[dict, int]]:
    """Resolve one ripeness condition and three quality conditions, each with three seeds."""
    ripeness = load_config(config_dir / "ripeness.yaml")
    quality = load_config(config_dir / "quality.yaml")
    ablation = load_config(config_dir / "ablation.yaml")
    for config in (ripeness, quality, ablation):
        validate_training_config(config)
    if {k: v for k, v in ablation.items() if k != "ablation_resolutions"} != quality:
        raise ValueError("Quality reference and ablation configurations must agree")
    configurations = [ripeness]
    for size in (quality["input_resolution"], *[s for s in ablation["ablation_resolutions"]
                                                    if s != quality["input_resolution"]]):
        config = deepcopy(ablation)
        config["input_resolution"] = size
        config["training"]["preprocessing"]["size"] = [size, size]
        if config["training"]["preprocessing"] != preprocessing_config(size):
            raise ValueError("Quality ablation preprocessing does not match the input size")
        validate_training_config(config)
        configurations.append(config)
    return [(config, seed) for config in configurations for seed in config["training_seeds"]]


def run_key(config: dict, seed: int) -> tuple[str, int, int]:
    return config["task"], config["input_resolution"], seed


def verified_result(run_dir: Path, config: dict, seed: int, commit: str,
                    data_root: Path, device: torch.device) -> dict:
    """Accept only complete, matching final runs with checked artifacts and validation coverage."""
    run = json.loads((run_dir / "run.json").read_text())
    if (run["status"] != "completed" or run["git_commit"] != commit
            or run["task"] != config["task"] or run["seed"] != seed
            or run["input_resolution"] != [config["input_resolution"]] * 2
            or run["config"] != training_metadata_config(config, phase="final", pretrained=True)
            or run["hardware"]["device"] != str(device)
            or run["split_manifest_hash"] != MANIFEST_HASHES[config["task"]]
            or run["run_id"] != run_dir.name or run["model_name"] != REFERENCE_ARCHITECTURE):
        raise ValueError(f"Final run does not match the frozen plan: {run_dir.name}")
    task = config["task"]
    validate_run_outputs(run, run_dir)
    if run["test_metrics"] is not None or run["prediction_paths"] != {"val": "predictions_val.csv"}:
        raise ValueError("Only validation outputs belong to the final training stage")
    metrics = json.loads((run_dir / "metrics.json").read_text())
    if not metrics["checkpoint_reload_verified"] or any(
        metrics[key] != value for key, value in run["validation_metrics"].items()
    ):
        raise ValueError("Stored validation metrics or checkpoint verification disagree")
    manifest_path = data_root / config["manifest_path"]
    if calculate_manifest_hash(manifest_path) != MANIFEST_HASHES[task]:
        raise ValueError("Data manifest no longer matches the frozen final plan")
    manifest = load_manifest(manifest_path)
    predictions = load_predictions(run_dir / "predictions_val.csv")
    match_predictions(manifest, predictions, task=task, split="val")
    with (run_dir / "training_history.csv").open() as stream:
        epochs = len(list(csv.DictReader(stream)))
    return {
        "task": task, "resolution": config["input_resolution"], "seed": seed,
        "run_id": run["run_id"], "best_epoch": metrics["best_epoch"],
        "epochs_completed": epochs, "macro_f1": metrics["macro_f1"],
        "accuracy": metrics["accuracy"], "loss": metrics["loss"],
        "duration_seconds": run["training_duration_seconds"],
        "checkpoint_reload_verified": True,
    }


def find_completed(results_root: Path, config: dict, seed: int, commit: str,
                   data_root: Path, device: torch.device) -> dict | None:
    """Resume a matching campaign without duplicating an already completed condition."""
    task = config["task"]
    parent = results_root / task / REFERENCE_ARCHITECTURE
    matches = []
    for path in sorted(parent.glob("*/run.json")):
        run = json.loads(path.read_text())
        if (run.get("git_commit") != commit or run.get("seed") != seed
                or run.get("config") != training_metadata_config(config, phase="final", pretrained=True)
                or run.get("hardware", {}).get("device") != str(device)):
            continue
        if run["status"] == "running":
            raise RuntimeError(f"Existing active or interrupted final run needs status review: {path.parent.name}")
        if run["status"] == "completed":
            matches.append(verified_result(path.parent, config, seed, commit, data_root, device))
    if len(matches) > 1:
        raise ValueError(f"Multiple completed runs match {run_key(config, seed)}")
    return matches[0] if matches else None


def save_summary(results_root: Path, results: list[dict], expected_count: int, commit: str) -> None:
    groups = []
    for task, size in dict.fromkeys((r["task"], r["resolution"]) for r in results):
        rows = [r for r in results if (r["task"], r["resolution"]) == (task, size)]
        group = {"task": task, "resolution": size, "n": len(rows)}
        for metric in ("macro_f1", "accuracy"):
            values = [r[metric] for r in rows]
            group[f"{metric}_mean"] = mean(values)
            group[f"{metric}_std"] = stdev(values) if len(values) > 1 else None
        groups.append(group)
    write_json(results_root / "k3_final_training_summary.json", {
        "git_commit": commit, "phase": "final", "split": "val",
        "expected_count": expected_count, "completed_count": len(results),
        "runs": results, "groups": groups,
    })


def run_final_suite(data_roots: dict[str, Path], results_root: Path, device: torch.device) -> list[dict]:
    plan = final_plan()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    results_root.mkdir(parents=True, exist_ok=True)
    lock_path = results_root / ".k3-final-training.lock"
    with lock_path.open("x") as lock:
        lock.write(str(os.getpid()))
    results = []
    try:
        for index, (config, seed) in enumerate(plan, start=1):
            task, size, _ = run_key(config, seed)
            print(f"[{index}/{len(plan)}] {task} {size}px seed={seed}", flush=True)
            existing = find_completed(results_root, config, seed, commit, data_roots[task], device)
            if existing is None:
                run_dir = run_training(config, data_roots[task], results_root, device, seed=seed, phase="final")
                result = verified_result(run_dir, config, seed, commit, data_roots[task], device)
            else:
                result = existing
                print(f"Reusing verified completed run {result['run_id']}", flush=True)
            results.append(result)
            save_summary(results_root, results, len(plan), commit)
            print(f"[{index}/{len(plan)}] Completed {result['run_id']} | "
                  f"Macro F1={result['macro_f1']:.4f} | accuracy={result['accuracy']:.4f}", flush=True)
            if device.type == "mps":
                torch.mps.empty_cache()
            elif device.type == "cuda":
                torch.cuda.empty_cache()
    finally:
        lock_path.unlink()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quality-data-root", required=True, type=Path)
    parser.add_argument("--ripeness-data-root", required=True, type=Path)
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--device", choices=["cuda", "mps", "cpu"], default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. In Colab select a GPU runtime.")
    if device.type == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS unavailable.")
    run_final_suite({"quality": args.quality_data_root, "ripeness": args.ripeness_data_root},
                    args.results_root, device)


if __name__ == "__main__":
    main()
