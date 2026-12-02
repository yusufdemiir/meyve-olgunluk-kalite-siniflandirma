"""Python representations of the CSV and JSON contracts.

Version 2 JSON paths are relative to the containing run directory.
Version 1 CSV layouts are identified by their headers.
Runtime checks live in the corresponding validator modules.
"""

from dataclasses import dataclass
from typing import TypedDict

SCHEMA_VERSION = 2
MANIFEST_COLUMNS = (
    "sample_id", "task", "dataset_id", "relative_path", "class_name",
    "label", "group_id", "split", "sha256",
)
LINEAGE_COLUMNS = (
    "sample_id", "task", "dataset_id", "source_relative_path",
    "source_sha256", "relative_path", "sha256", "transform_id",
)
EXCLUSION_COLUMNS = (
    "sample_id", "task", "dataset_id", "source_relative_path",
    "source_sha256", "class_name", "reason", "related_sample_ids", "review_notes",
)
PREDICTION_COLUMNS = ("sample_id", "task", "split", "y_true", "y_pred", "confidence")


@dataclass(frozen=True)
class ManifestRecord:
    sample_id: str
    task: str
    dataset_id: str
    relative_path: str
    class_name: str
    label: int
    group_id: str
    split: str
    sha256: str


@dataclass(frozen=True)
class ExclusionRecord:
    sample_id: str
    task: str
    dataset_id: str
    source_relative_path: str
    source_sha256: str
    class_name: str
    reason: str
    related_sample_ids: tuple[str, ...]
    review_notes: str


@dataclass(frozen=True)
class LineageRecord:
    sample_id: str
    task: str
    dataset_id: str
    source_relative_path: str
    source_sha256: str
    relative_path: str
    sha256: str
    transform_id: str


@dataclass(frozen=True)
class PredictionRecord:
    sample_id: str
    task: str
    split: str
    y_true: int
    y_pred: int
    confidence: float
    probabilities: tuple[float, ...]


class ExperimentMetadata(TypedDict):
    schema_version: int
    run_id: str
    model_name: str
    task: str
    seed: int | None
    input_resolution: list[int] | None
    dataset_version: str
    split_manifest_hash: str
    git_commit: str
    config: dict[str, object]
    training_duration_seconds: float | None
    hardware: dict[str, str]
    python_version: str
    library_versions: dict[str, str]
    validation_metrics: dict[str, object] | None
    test_metrics: dict[str, object] | None
    checkpoint_path: str | None
    prediction_paths: dict[str, str]
    test_protocol_frozen: bool
    status: str
    status_detail: str | None


class ValidationMetric(TypedDict):
    name: str
    value: float


class CheckpointMetadata(TypedDict):
    schema_version: int
    task: str
    architecture: str
    class_mapping: dict[str, int]
    state_dict_path: str
    state_dict_sha256: str
    input_resolution: list[int]
    preprocessing_config: dict[str, object]
    training_seed: int
    best_epoch: int
    validation_metric: ValidationMetric
    dataset_version: str
    split_manifest_hash: str
    git_commit: str
    experiment_config: dict[str, object]
