"""Score the fixed CLIP prompts on K1 images."""

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import yaml
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.metrics import ConfusionMatrixDisplay

from src.baselines.svm_classifier import validation_metrics
from src.common.artifacts import (
    create_run_directory,
    validate_run_metadata,
    validate_run_outputs,
)
from src.common.constants import TASKS, get_class_names
from src.common.manifest import calculate_manifest_hash, validate_manifest
from src.common.predictions import load_predictions, match_predictions, save_predictions
from src.common.schemas import SCHEMA_VERSION, ManifestRecord, PredictionRecord

MODEL_ID = "openai/clip-vit-base-patch32"
MODEL_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
WEIGHTS_SHA256 = "a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f"
PROMPT_SETS = ("P1", "P2")
VALIDATION_COUNTS = {"ripeness": 292, "quality": 169}
P2_ASSUMPTION = (
    "Approximate visual proxies for dataset labels. Class_A can have spots; "
    "the presence of a blemish alone does not determine quality."
)
PROMPTS = {
    "ripeness": {
        "P1": {
            "Unripe": "A photo of an unripe banana.",
            "Half_Ripe": "A photo of a half-ripe banana.",
            "Ripe": "A photo of a ripe banana.",
            "Overripe": "A photo of an overripe banana.",
        },
        "P2": {
            "Unripe": "A photo of an unripe banana with predominantly green peel.",
            "Half_Ripe": "A photo of a partially ripe banana with green and yellow peel.",
            "Ripe": "A photo of a ripe banana with predominantly yellow peel.",
            "Overripe": "A photo of an overripe banana with extensive brown spotting or darkened peel.",
        },
    },
    "quality": {
        "P1": {
            "Class_A": "A photo of a high-quality banana.",
            "Class_B": "A photo of a medium-quality banana.",
            "Defect": "A photo of a defective banana.",
        },
        "P2": {
            "Class_A": "A photo of a high-quality banana with relatively clean and intact peel.",
            "Class_B": "A photo of a banana with minor surface blemishes or small brown spots.",
            "Defect": "A photo of a defective banana with significant visible surface damage or discoloration.",
        },
    },
}


def ordered_prompts(task: str, prompt_set: str) -> list[str]:
    """Return one prompt per class in the shared class-index order."""
    names = get_class_names(task)
    prompts = PROMPTS[task][prompt_set]
    if set(names) != prompts.keys():
        raise ValueError(f"{task}/{prompt_set}: expected exactly one prompt per class")
    return [prompts[name] for name in names]


def logits_to_probabilities(logits: torch.Tensor) -> torch.Tensor:
    """Normalize scores across one prompt set's class columns."""
    if logits.ndim != 2 or not logits.numel() or not torch.isfinite(logits).all():
        raise ValueError("Expected a nonempty 2D tensor of finite CLIP logits")
    return torch.softmax(logits, dim=1, dtype=torch.float64)


@torch.inference_mode()
def predict_prompt_sets(model, processor, dataset, *, task: str, device: torch.device,
                        batch_size: int = 16, limit: int | None = None, split: str = "val"):
    """Use one forward per batch. Explicit final test inference uses P2 only."""
    if split not in ("val", "test") or (split == "test" and limit is not None):
        raise ValueError("CLIP expects validation or a complete final test split")
    if dataset.task != task or dataset.split != split or any(
        row["task"] != task or row["split"] != split for row in dataset.records
    ):
        expected = "validation" if split == "val" else "test"
        raise ValueError(f"CLIP expects the requested task's {expected} split")
    if batch_size < 1 or (limit is not None and limit < 1):
        raise ValueError("Batch size and smoke limit must be positive")
    model.eval().requires_grad_(False)
    count = len(dataset) if limit is None else min(len(dataset), limit)
    if not count:
        raise ValueError("The requested dataset is empty")
    prompt_sets = PROMPT_SETS if split == "val" else ("P2",)
    prompt_rows = [prompt for name in prompt_sets for prompt in ordered_prompts(task, name)]
    started = perf_counter()
    tokens = processor(text=prompt_rows, padding=True, return_tensors="pt")
    text_inputs = {k: tokens[k].to(device) for k in ("input_ids", "attention_mask") if k in tokens}
    shared_seconds = perf_counter() - started
    score_seconds = dict.fromkeys(prompt_sets, 0.0)
    scores = {name: [] for name in prompt_sets}
    classes = len(get_class_names(task))
    for start in range(0, count, batch_size):
        started = perf_counter()
        photos = [dataset.get_rgb(i) for i in range(start, min(start + batch_size, count))]
        pixels = processor(images=photos, return_tensors="pt")["pixel_values"].to(device)
        logits = model(pixel_values=pixels, **text_inputs).logits_per_image.cpu()
        if logits.shape != (len(photos), len(prompt_rows)):
            raise ValueError("CLIP returned unexpected image-text logits shape")
        shared_seconds += perf_counter() - started
        for i, name in enumerate(prompt_sets):
            started = perf_counter()
            probabilities = logits_to_probabilities(logits[:, i * classes:(i + 1) * classes])
            scores[name].append(probabilities.numpy())
            score_seconds[name] += perf_counter() - started
    return {name: np.concatenate(parts) for name, parts in scores.items()}, shared_seconds, score_seconds


def validation_records(dataset, *, task: str) -> list[ManifestRecord]:
    """Check the loader's validation rows via the shared manifest contract."""
    records = [
        ManifestRecord(**{
            **row, "label": int(row["label"]), "group_id": f"{task}:{row['group_id']}",
        })
        for row in dataset.records
    ]
    if any(record.task != task or record.split != "val" for record in records):
        raise ValueError("Unexpected task or split in CLIP validation dataset")
    validate_manifest(records)
    return records


def validation_predictions(task: str, records: list[ManifestRecord], probabilities: np.ndarray):
    """Create shared prediction records in the same order as the input images."""
    if any(record.split != "val" for record in records):
        raise ValueError("CLIP predictions are limited to validation")
    predictions = []
    for row, scores in zip(records, probabilities, strict=True):
        label = int(scores.argmax())
        predictions.append(PredictionRecord(
            row.sample_id, task, "val", row.label, label, float(scores[label]), tuple(scores.tolist()),
        ))
    match_predictions(records, predictions, task=task, split="val")
    return predictions


def load_clip(model_dir: Path, device: torch.device):
    """Load the pinned, verified OpenAI weights with PyTorch's weights-only loader."""
    from transformers import CLIPModel, CLIPProcessor

    with (model_dir / "pytorch_model.bin").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != WEIGHTS_SHA256:
            raise ValueError("Local CLIP weights do not match the pinned Hugging Face revision")
    processor = CLIPProcessor.from_pretrained(model_dir, local_files_only=True, use_fast=False)
    model = CLIPModel.from_pretrained(
        model_dir, local_files_only=True, use_safetensors=False, weights_only=True,
    )
    return model.to(device).eval().requires_grad_(False), processor


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _write_metrics(run_dir: Path, metrics: dict, task: str, prompt_set: str) -> None:
    _write_json(run_dir / "metrics.json", metrics)
    with (run_dir / "class_metrics_val.csv").open("x", encoding="utf-8", newline="") as stream:
        rows = metrics["per_class"]
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    figure = Figure(figsize=(5.8, 4.7), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    ConfusionMatrixDisplay(
        np.asarray(metrics["confusion_matrix"]), display_labels=get_class_names(task),
    ).plot(ax=axes, cmap="Blues", colorbar=False, xticks_rotation=25)
    axes.set_title(f"{task} | CLIP {prompt_set} validation")
    (run_dir / "figures").mkdir()
    figure.savefig(run_dir / "figures" / "confusion_matrix_val.png", dpi=150)


def run_validation(model, processor, datasets, *, results_root: Path, device: torch.device,
                   batch_size: int, dataset_version: str, manifest_sha256: str) -> None:
    """Reserve four runs and publish all prompts before computing any validation scores."""
    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    source_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    metrics_source_sha256 = hashlib.sha256(
        Path(__file__).with_name("svm_classifier.py").read_bytes(),
    ).hexdigest()
    image_processor = processor.image_processor
    processing = json.loads(image_processor.to_json_string())
    processor_fields = (
        "do_convert_rgb", "do_resize", "size", "resample", "do_center_crop", "crop_size",
        "do_rescale", "rescale_factor", "do_normalize", "image_mean", "image_std",
    )
    preprocessing = {key: processing[key] for key in processor_fields if key in processing}
    preprocessing["implementation"] = type(image_processor).__name__
    resolution = model.config.vision_config.image_size
    libraries = {name: version(name) for name in (
        "torch", "torchvision", "transformers", "huggingface-hub", "tokenizers", "safetensors",
        "pillow", "numpy", "scikit-learn", "matplotlib", "PyYAML",
    )}
    hardware = {
        "device": str(device),
        "name": torch.cuda.get_device_name(device) if device.type == "cuda"
        else (platform.processor() or platform.machine()),
    }
    runs = {}
    try:
        for task in TASKS:
            for name in PROMPT_SETS:
                prompts = {
                    "set": name, "task": task, "class_order": list(get_class_names(task)),
                    "texts": ordered_prompts(task, name), "assumption": P2_ASSUMPTION if name == "P2" else None,
                    "selection_rule": "Highest validation macro F1; prefer P1 on an exact tie.",
                }
                run_dir = create_run_directory(results_root, task=task, model_name="clip")
                config = {
                    "model": MODEL_ID, "revision": MODEL_REVISION, "weights_sha256": WEIGHTS_SHA256,
                    "prompt_set": name, "prompts": prompts, "batch_size": batch_size,
                    "image_preprocessing": preprocessing, "eval_mode": True, "gradients": False,
                    "scores": "Softmax over this prompt set; uncalibrated",
                    "seed_reason": "Fixed manifest and prompts with evaluation-only inference.",
                    "torch_cpu_threads": torch.get_num_threads(),
                    "source_sha256": source_sha256, "metrics_source_sha256": metrics_source_sha256,
                }
                metadata = {
                    "schema_version": SCHEMA_VERSION, "run_id": run_dir.name, "model_name": "clip",
                    "task": task, "seed": None, "input_resolution": [resolution, resolution],
                    "dataset_version": dataset_version, "split_manifest_hash": manifest_sha256,
                    "git_commit": git_commit, "config": config,
                    "training_duration_seconds": 0, "hardware": hardware,
                    "python_version": platform.python_version(), "library_versions": libraries,
                    "validation_metrics": None, "test_metrics": None, "checkpoint_path": None,
                    "prediction_paths": {}, "test_protocol_frozen": False,
                    "status": "running", "status_detail": None,
                }
                validate_run_metadata(metadata)
                runs[task, name] = (run_dir, metadata)
                _write_json(run_dir / "prompts.json", prompts)
                _write_json(run_dir / "run.json", metadata)

        for task, dataset in datasets.items():
            records = validation_records(dataset, task=task)
            probabilities, shared, scoring = predict_prompt_sets(
                model, processor, dataset, task=task, device=device, batch_size=batch_size,
            )
            predictions = {
                name: validation_predictions(task, records, values)
                for name, values in probabilities.items()
            }
            by_set = {
                name: validation_metrics([row.y_true for row in preds], [row.y_pred for row in preds], task=task)
                for name, preds in predictions.items()
            }
            winner = max(PROMPT_SETS, key=lambda name: by_set[name]["macro_f1"])
            for name in PROMPT_SETS:
                run_dir, metadata = runs[task, name]
                timing = {
                    "shared_batch_inference_seconds": shared, "prompt_softmax_seconds": scoring[name],
                    "inference_seconds": shared + scoring[name], "shared_with": list(PROMPT_SETS),
                }
                metadata["config"].update(timing=timing, selected_candidate=name == winner)
                path = run_dir / "predictions_val.csv"
                save_predictions(path, predictions[name])
                match_predictions(records, load_predictions(path), task=task, split="val")
                _write_metrics(run_dir, {**by_set[name], "timing": timing}, task, name)
                (run_dir / "config.yaml").write_text(
                    yaml.safe_dump(metadata["config"], sort_keys=False), encoding="utf-8",
                )
                metadata.update(status="completed", validation_metrics=by_set[name],
                                prediction_paths={"val": path.name})
                validate_run_outputs(metadata, run_dir)
                _write_json(run_dir / "run.json", metadata)
                print(json.dumps({
                    "task": task, "prompt_set": name, "run": str(run_dir),
                    "selected_candidate": name == winner, **by_set[name], **timing,
                }), flush=True)
    except (Exception, KeyboardInterrupt) as error:
        for directory, metadata in runs.values():
            if metadata["status"] == "running":
                metadata.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                                status_detail=type(error).__name__)
                _write_json(directory / "run.json", metadata)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--dataset-version", required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--smoke-count", type=int, help="Run this many validation images per task without writing runs")
    args = parser.parse_args()
    digest = calculate_manifest_hash(args.manifest)
    if digest != args.manifest_sha256:
        raise ValueError("Original K1 manifest SHA-256 does not match the requested revision")
    k1_dir = args.manifest.resolve().parent
    if not (k1_dir / "dataset.py").is_file():
        parser.error("--manifest must refer to the K1 CSV beside dataset.py")
    sys.path.insert(0, str(k1_dir))
    try:
        from dataset import FruitDataset
    finally:
        sys.path.pop(0)
    datasets = {
        task: FruitDataset(args.manifest, args.data_root, task=task, split="val") for task in TASKS
    }
    for task, dataset in datasets.items():
        records = validation_records(dataset, task=task)
        if len(records) != VALIDATION_COUNTS[task]:
            raise ValueError(f"Unexpected {task} validation count: {len(records)}")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model, processor = load_clip(args.model_dir, device)
    if args.smoke_count is not None:
        for task, dataset in datasets.items():
            scores, _, _ = predict_prompt_sets(
                model, processor, dataset, task=task, device=device,
                batch_size=args.batch_size, limit=args.smoke_count,
            )
            rows = validation_records(dataset, task=task)[:args.smoke_count]
            for probabilities in scores.values():
                validation_predictions(task, rows, probabilities)
            print(json.dumps({"smoke": task, "device": str(device),
                              "shapes": {key: value.shape for key, value in scores.items()}}))
        return
    run_validation(
        model, processor, datasets, results_root=args.results_root, device=device,
        batch_size=args.batch_size, dataset_version=args.dataset_version, manifest_sha256=digest,
    )


if __name__ == "__main__":
    main()
