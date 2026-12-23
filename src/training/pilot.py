"""K3 EfficientNet-B0 train/validation loop and pilot entry point."""

import argparse
import csv
import json
import platform
import subprocess
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torchvision
import yaml
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch import nn

from src.common._validation import file_sha256
from src.common.artifacts import (
    create_run_directory, validate_run_metadata, validate_run_outputs,
)
from src.common.config import load_config, validate_training_config
from src.common.constants import REFERENCE_ARCHITECTURE, TASKS, TRAINING_SEEDS, get_class_mapping
from src.common.manifest import (
    get_split_records, load_manifest, validate_manifest, validate_manifest_files,
)
from src.common.paths import resolve_under_root
from src.common.predictions import match_predictions, save_predictions
from src.common.reproducibility import seed_everything
from src.common.schemas import SCHEMA_VERSION, PredictionRecord
from src.data.k1.torch_dataset import TorchFruitDataset, make_torch_loader
from src.models.efficientnet import (
    create_model, enter_pilot_train_mode, freeze_early_features,
    load_checkpoint, make_preprocessing, preprocessing_config,
)


QUALITY_HASH = "a83966a1c110e07032b02fefc5f1a2b1e62a5c5a3e6ff397ed02a753b7788b16"
RIPENESS_HASH = "6cd8fa2902deae45d290b1e629f29491fd8ecaa57fc7dde327f0829794e23d18"
MANIFEST_HASHES = {"quality": QUALITY_HASH, "ripeness": RIPENESS_HASH}
PILOT_PROFILES = ("smoke", "reference", "lower_lr", "deeper", "deep4")
SEED = 42


def pilot_config(task: str = "quality", profile: str = "smoke", *, epochs: int | None = None) -> dict:
    get_class_mapping(task)
    if profile not in PILOT_PROFILES:
        raise ValueError(f"Unknown pilot profile: {profile}")
    config = load_config(Path(__file__).resolve().parents[2] / f"configs/{task}.yaml")
    head_lr, backbone_lr = (0.0003, 0.00003) if profile == "lower_lr" else (0.001, 0.0001)
    trainable_blocks = {"deeper": 2, "deep4": 4}.get(profile, 1)
    config["training"] = {
        "learning_rate": head_lr,
        "batch_size": 16,
        "epochs": 2 if profile == "smoke" else 6,
        "optimizer": {"name": "AdamW", "backbone_lr": backbone_lr, "weight_decay": 0.0001},
        "early_stopping": {"enabled": False} if profile == "smoke" else {"enabled": True, "patience": 3},
        "freeze_policy": {"last_feature_blocks": trainable_blocks, "train_classifier": True},
        "augmentation": {"horizontal_flip_probability": 0.5},
        "preprocessing": preprocessing_config(config["input_resolution"]),
    }
    if epochs is not None:
        config["training"]["epochs"] = epochs
    validate_training_config(config)
    return config


def balanced_class_weights(train_records, task: str) -> list[float]:
    """Inverse-frequency class weights fitted exclusively on frozen train records."""
    labels = list(get_class_mapping(task).values())
    if any(row.task != task or row.split != "train" for row in train_records):
        raise ValueError("Class weights must use only the selected task's train split")
    counts = Counter(row.label for row in train_records)
    if set(counts) != set(labels):
        raise ValueError("Every class must be present in the train split")
    return [len(train_records) / (len(labels) * counts[label]) for label in labels]


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def evaluate(model, loader, device, task, *, split="val"):
    if split not in ("val", "test"):
        raise ValueError("Evaluation split must be val or test")
    model.eval()
    rows = []
    loss_sum = 0.0
    with torch.inference_mode():
        for batch in loader:
            labels = batch["label"].to(device)
            logits = model(batch["image"].to(device))
            loss_sum += nn.functional.cross_entropy(logits, labels, reduction="sum").item()
            probabilities = logits.cpu().double().softmax(dim=1).tolist()
            for sample_id, label, values in zip(batch["sample_id"], labels.tolist(), probabilities):
                pred = values.index(max(values))
                rows.append(PredictionRecord(
                    sample_id, task, split, label, pred, values[pred], tuple(values),
                ))
    labels = list(get_class_mapping(task).values())
    y_true = [row.y_true for row in rows]
    y_pred = [row.y_pred for row in rows]
    metrics = {
        "loss": loss_sum / len(rows),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
    return metrics, rows


def run_pilot(data_root: Path, results_root: Path, device: torch.device, *,
              task: str = "quality", profile: str = "smoke",
              epochs: int | None = None,
              seed: int = SEED, class_weighting: bool = False,
              expected_hash: str | None = None, pretrained: bool = True) -> Path:
    config = pilot_config(task, profile, epochs=epochs)
    return run_training(
        config, data_root, results_root, device, seed=seed, phase="pilot",
        profile=profile, class_weighting=class_weighting,
        expected_hash=expected_hash, pretrained=pretrained,
    )


def training_metadata_config(config: dict, *, phase: str, pretrained: bool,
                             profile: str | None = None, weight_values: list[float] | None = None) -> dict:
    metadata = dict(
        config, phase=phase,
        pretrained_weights="IMAGENET1K_V1" if pretrained else "none",
        training_loss={"name": "cross_entropy",
                       "class_weighting": "balanced" if weight_values is not None else "none",
                       "class_weights": weight_values},
    )
    if profile is not None:
        metadata["pilot_profile"] = profile
    return metadata


def run_training(config: dict, data_root: Path, results_root: Path, device: torch.device, *,
                 seed: int, phase: str, profile: str | None = None,
                 class_weighting: bool = False, expected_hash: str | None = None,
                 pretrained: bool = True) -> Path:
    """Train one fresh model, select on validation, and verify its checkpoint."""
    if type(seed) is not int or seed not in TRAINING_SEEDS:
        raise ValueError(f"Training seed must be one of {TRAINING_SEEDS}")
    if phase not in ("pilot", "final"):
        raise ValueError(f"Unknown training phase: {phase}")
    validate_training_config(config)
    task = config["task"]
    training = config["training"]
    if training["preprocessing"]["size"] != [config["input_resolution"]] * 2:
        raise ValueError("Preprocessing size must match the configured input resolution")
    manifest = resolve_under_root(data_root, config["manifest_path"])
    manifest_hash = file_sha256(manifest)
    if manifest_hash != (expected_hash if expected_hash is not None else MANIFEST_HASHES[task]):
        raise ValueError(f"K1 {task} manifest hash mismatch")
    records = load_manifest(manifest)
    validate_manifest(records, final=True)
    train_records = get_split_records(records, task, "train")
    val_records = get_split_records(records, task, "val")
    validate_manifest_files(train_records + val_records, data_root)
    weight_values = balanced_class_weights(train_records, task) if class_weighting else None
    seed_everything(seed)
    transform = make_preprocessing(training["preprocessing"])
    datasets = {
        split: TorchFruitDataset(
            manifest, data_root, task=task, split=split, image_transform=transform,
            random_hflip=training["augmentation"]["horizontal_flip_probability"] if split == "train" else 0,
            seed=seed,
        )
        for split in ("train", "val")
    }
    loaders = {
        split: make_torch_loader(ds, batch_size=training["batch_size"], shuffle=split == "train", seed=seed)
        for split, ds in datasets.items()
    }
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    model_name = "efficientnet_b0_pilot" if phase == "pilot" else REFERENCE_ARCHITECTURE
    run_dir = create_run_directory(results_root, task=task, model_name=model_name)
    metadata_config = training_metadata_config(config, phase=phase, pretrained=pretrained,
                                              profile=profile, weight_values=weight_values)
    meta = {
        "schema_version": SCHEMA_VERSION, "run_id": run_dir.name,
        "model_name": model_name, "task": task, "seed": seed,
        "input_resolution": [config["input_resolution"]] * 2,
        "dataset_version": config["dataset_version"], "split_manifest_hash": manifest_hash,
        "git_commit": commit, "config": metadata_config, "training_duration_seconds": None,
        "hardware": {"device": str(device), "name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.machine()},
        "python_version": platform.python_version(),
        "library_versions": {"torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
                             "numpy": str(np.__version__)},
        "validation_metrics": None, "test_metrics": None, "checkpoint_path": None,
        "prediction_paths": {}, "test_protocol_frozen": False, "status": "running",
        "status_detail": None,
    }
    validate_run_metadata(meta)
    write_json(run_dir / "run.json", meta)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(metadata_config, sort_keys=False))
    checkpoint_dir = run_dir / "checkpoint"
    checkpoint_dir.mkdir()
    start = time.monotonic()
    print(f"Run: {run_dir} | {task} {config['input_resolution']}px seed={seed} | "
          f"train={len(train_records)}, val={len(val_records)} | {device}", flush=True)
    try:
        model = create_model(task, pretrained=pretrained).to(device)
        loss_weights = torch.tensor(weight_values, dtype=torch.float32, device=device) if weight_values is not None else None
        trainable_blocks = training["freeze_policy"]["last_feature_blocks"]
        freeze_early_features(model, trainable_blocks)
        optimizer_cfg = training["optimizer"]
        optimizer = torch.optim.AdamW([
            {"params": model.features[-trainable_blocks:].parameters(), "lr": optimizer_cfg["backbone_lr"]},
            {"params": model.classifier.parameters(), "lr": training["learning_rate"]},
        ], weight_decay=optimizer_cfg["weight_decay"])
        best_score = -1.0
        with (run_dir / "training_history.csv").open("w", newline="") as stream:
            history = csv.writer(stream)
            history.writerow(["epoch", "train_loss", "val_loss", "val_macro_f1", "val_accuracy"])
            for epoch in range(1, training["epochs"] + 1):
                datasets["train"].set_epoch(epoch)
                enter_pilot_train_mode(model, trainable_blocks)
                train_loss = 0.0
                train_loss_weight = 0.0
                for batch in loaders["train"]:
                    if time.monotonic() - start > config["max_training_duration_seconds"]:
                        raise TimeoutError("Training time limit")
                    labels = batch["label"].to(device)
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(batch["image"].to(device))
                    loss = nn.functional.cross_entropy(logits, labels, weight=loss_weights)
                    if not torch.isfinite(loss):
                        raise ValueError("Non-finite training loss")
                    loss.backward()
                    optimizer.step()
                    batch_weight = labels.numel() if loss_weights is None else loss_weights[labels].sum().item()
                    train_loss += loss.item() * batch_weight
                    train_loss_weight += batch_weight
                train_loss /= train_loss_weight
                metrics, rows = evaluate(model, loaders["val"], device, task)
                if time.monotonic() - start > config["max_training_duration_seconds"]:
                    raise TimeoutError("Training time limit")
                history.writerow([epoch, train_loss, metrics["loss"], metrics["macro_f1"], metrics["accuracy"]])
                stream.flush()
                print(f"Epoch {epoch}: train_loss={train_loss:.4f}, val_loss={metrics['loss']:.4f}, "
                      f"val_macro_f1={metrics['macro_f1']:.4f}, val_accuracy={metrics['accuracy']:.4f}", flush=True)
                if metrics["macro_f1"] > best_score:
                    best_score, best_epoch, best_rows, best_metrics = metrics["macro_f1"], epoch, rows, metrics
                    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, checkpoint_dir / "model.pt")
                early_stopping = training["early_stopping"]
                if early_stopping["enabled"] and epoch - best_epoch >= early_stopping["patience"]:
                    print(f"Early stopping: no Macro F1 improvement for {early_stopping['patience']} epochs", flush=True)
                    break
        checkpoint = {
            "schema_version": SCHEMA_VERSION, "task": task, "architecture": REFERENCE_ARCHITECTURE,
            "class_mapping": get_class_mapping(task), "state_dict_path": "checkpoint/model.pt",
            "state_dict_sha256": file_sha256(checkpoint_dir / "model.pt"),
            "input_resolution": meta["input_resolution"], "preprocessing_config": training["preprocessing"],
            "training_seed": seed, "best_epoch": best_epoch,
            "validation_metric": {"name": "macro_f1", "value": best_score},
            "dataset_version": config["dataset_version"], "split_manifest_hash": manifest_hash,
            "git_commit": commit, "experiment_config": metadata_config,
        }
        write_json(checkpoint_dir / "metadata.json", checkpoint)
        restored, _ = load_checkpoint(run_dir)
        _, restored_rows = evaluate(restored.to(device), loaders["val"], device, task)
        if [(r.sample_id, r.y_pred) for r in best_rows] != [(r.sample_id, r.y_pred) for r in restored_rows]:
            raise ValueError("Reloaded checkpoint changed validation predictions")
        np.testing.assert_allclose(
            [r.probabilities for r in best_rows], [r.probabilities for r in restored_rows],
            rtol=1e-4, atol=1e-6,
        )
        match_predictions(records, best_rows, task=task, split="val")
        if time.monotonic() - start > config["max_training_duration_seconds"]:
            raise TimeoutError("Training time limit")
        save_predictions(run_dir / "predictions_val.csv", best_rows)
        write_json(run_dir / "metrics.json", best_metrics | {"best_epoch": best_epoch, "checkpoint_reload_verified": True})
        meta.update(
            validation_metrics=best_metrics, checkpoint_path="checkpoint/metadata.json",
            prediction_paths={"val": "predictions_val.csv"}, status="completed",
            training_duration_seconds=time.monotonic() - start,
        )
        validate_run_outputs(meta, run_dir)
        write_json(run_dir / "run.json", meta)
        print(f"Completed: {run_dir}", flush=True)
    except (Exception, KeyboardInterrupt) as exc:
        meta.update(
            status="interrupted" if isinstance(exc, (TimeoutError, KeyboardInterrupt)) else "failed",
            status_detail=type(exc).__name__,
            training_duration_seconds=time.monotonic() - start,
            validation_metrics=None, checkpoint_path=None, prediction_paths={},
        )
        write_json(run_dir / "run.json", meta)
        raise
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--device", choices=["cuda", "cpu", "mps"], default="cuda")
    parser.add_argument("--task", choices=TASKS, default="quality")
    parser.add_argument("--profile", choices=PILOT_PROFILES, default="smoke")
    parser.add_argument("--epochs", type=int, help="Override the pilot epoch limit")
    parser.add_argument("--seed", type=int, choices=TRAINING_SEEDS, default=SEED)
    parser.add_argument("--class-weighting", action="store_true", help="Use balanced train-only class weights")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. In Colab select a GPU runtime.")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS unavailable.")
    run_pilot(args.data_root, args.results_root, torch.device(args.device),
              task=args.task, profile=args.profile, epochs=args.epochs,
              seed=args.seed, class_weighting=args.class_weighting)


if __name__ == "__main__":
    main()
