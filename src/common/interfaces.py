"""Typed module boundaries only; implementations belong to K1–K4."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Generic, Protocol, TypedDict, TypeVar

from .schemas import CheckpointMetadata, ManifestRecord, PredictionRecord

if TYPE_CHECKING:
    from PIL.Image import Image
    from torch import Tensor

_BaselineModel = TypeVar("_BaselineModel")


class DatasetSample(TypedDict):
    image: Tensor
    label: int
    sample_id: str


class DatasetBatch(TypedDict):
    image: Tensor
    label: Tensor
    sample_id: Sequence[str]


class ImageTransform(Protocol):
    def __call__(self, image: Image) -> Tensor:
        """Transform a clean RGB image to CHW float32 for the chosen model."""
        ...


class ImageDataset(Protocol):
    def __len__(self) -> int: ...

    def __getitem__(self, index: int) -> DatasetSample: ...


class DataPipeline(Protocol):
    def records(
        self, manifest: Sequence[ManifestRecord], *, task: str, split: str,
    ) -> Sequence[ManifestRecord]:
        """Select records from the provided frozen task manifest."""
        ...

    def open_image(self, record: ManifestRecord, *, data_root: Path) -> Image:
        """Open the shared, cleaned RGB image before model-specific transforms."""
        ...

    def create_dataset(
        self, records: Sequence[ManifestRecord], *, data_root: Path, transform: ImageTransform,
    ) -> ImageDataset: ...

    def create_dataloader(
        self, dataset: ImageDataset, *, batch_size: int, split: str, seed: int,
    ) -> Iterable[DatasetBatch]:
        """Return NCHW float32 images, N int64 labels and N aligned sample IDs."""
        ...


class LogitModel(Protocol):
    def forward(self, images: Tensor) -> Tensor:
        """Return N × C raw logits for N images in the task's central order."""
        ...


class ModelFactory(Protocol):
    def input_resolution(self, config: dict) -> tuple[int, int]:
        """Return (height, width) for the resolved configuration."""
        ...

    def create_model(
        self, *, task: str, architecture: str, input_resolution: tuple[int, int],
    ) -> LogitModel:
        """Create a model with the central task's number of classes."""
        ...

    def load_checkpoint(
        self, metadata: CheckpointMetadata, *, verified_weights_path: Path,
    ) -> LogitModel:
        """Rebuild the model from validated metadata and verified tensor weights."""
        ...


class BaselinePipeline(Protocol, Generic[_BaselineModel]):
    def fit(
        self, train: Sequence[ManifestRecord], *, data_root: Path, config: dict,
    ) -> _BaselineModel:
        """Learn from train records only, preserving group separation in inner splits."""
        ...

    def evaluate_validation(
        self, model: _BaselineModel, validation: Sequence[ManifestRecord], *, data_root: Path,
    ) -> Sequence[PredictionRecord]:
        """Generate shared validation predictions for K4's evaluator."""
        ...

    def predict(
        self, model: _BaselineModel, records: Sequence[ManifestRecord], *, data_root: Path,
    ) -> Sequence[PredictionRecord]:
        """Return central-order predictions. For CLIP, the model stays frozen."""
        ...


class EvaluationResult(TypedDict):
    macro_f1: float
    accuracy: float
    precision: dict[str, float | None]
    recall: dict[str, float | None]
    confusion_matrix: list[list[int]]
    quadratic_weighted_kappa: float | None


class Evaluator(Protocol):
    def evaluate(
        self, manifest: Sequence[ManifestRecord], predictions: Sequence[PredictionRecord],
        *, task: str, split: str,
    ) -> EvaluationResult:
        """Require exact ID coverage; return metrics and central-order matrix."""
        ...


class ExplanationArtifact(TypedDict):
    sample_id: str
    target_label: int
    relative_path: str


class Explainer(Protocol):
    def load_checkpoint(
        self, metadata: CheckpointMetadata, *, verified_weights_path: Path,
    ) -> LogitModel:
        """Reuse K3 model reconstruction for an already verified checkpoint."""
        ...

    def explain(
        self, model: LogitModel, image: Tensor, *, target_label: int,
        sample_id: str, output_root: Path,
    ) -> ExplanationArtifact:
        """Produce a rooted artifact linked to its sample and target class."""
        ...
