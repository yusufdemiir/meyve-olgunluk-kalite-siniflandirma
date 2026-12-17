"""Read, validate and exchange task-specific prediction CSV files."""

import csv
import math
from collections.abc import Iterable
from pathlib import Path
from tempfile import NamedTemporaryFile

from ._validation import read_csv_rows, require_split, require_text
from .constants import PROBABILITY_TOLERANCE, get_class_name, get_num_classes
from .manifest import get_split_records, validate_manifest
from .schemas import PREDICTION_COLUMNS, ManifestRecord, PredictionRecord


def prediction_columns(task: str) -> tuple[str, ...]:
    return PREDICTION_COLUMNS + tuple(f"prob_{i}" for i in range(get_num_classes(task)))


def _is_probability(value: object) -> bool:
    return type(value) in (int, float) and 0 <= value <= 1 and math.isfinite(value)


def validate_predictions(records: Iterable[PredictionRecord]) -> None:
    seen = set()
    scope = None
    for row in records:
        require_text(row.sample_id, "sample_id")
        require_split(row.split)
        get_class_name(row.task, row.y_true)
        get_class_name(row.task, row.y_pred)
        row_scope = (row.task, row.split)
        if scope is None:
            scope = row_scope
        if scope != row_scope:
            raise ValueError("A prediction file must contain a single task and split")
        if row.sample_id in seen:
            raise ValueError(f"Duplicate sample_id: {row.sample_id}")
        seen.add(row.sample_id)

        probabilities = row.probabilities
        if not isinstance(probabilities, (tuple, list)) or len(probabilities) != get_num_classes(
            row.task,
        ):
            raise ValueError(f"{row.sample_id}: wrong number of probability columns")
        if not all(map(_is_probability, probabilities)):
            raise ValueError(f"{row.sample_id}: probabilities must be finite and within [0, 1]")
        if not math.isclose(
            math.fsum(probabilities), 1.0, rel_tol=0.0, abs_tol=PROBABILITY_TOLERANCE,
        ):
            raise ValueError(f"{row.sample_id}: probability sum must be 1 within tolerance")
        if not _is_probability(row.confidence) or row.confidence != probabilities[row.y_pred]:
            raise ValueError(f"{row.sample_id}: confidence must equal the y_pred probability")
        # Sequence.index selects the first maximum in central class order.
        if row.y_pred != probabilities.index(max(probabilities)):
            raise ValueError(f"{row.sample_id}: y_pred must follow argmax with first-index ties")
    if scope is None:
        raise ValueError("Prediction file contains no records")


def load_predictions(path: str | Path) -> list[PredictionRecord]:
    records = []
    for header, line, row in read_csv_rows(path, PREDICTION_COLUMNS):
        task = row["task"]
        expected = prediction_columns(task)
        if header != expected:
            raise ValueError(f"{path}:{line}: wrong probability columns or column order for {task}")
        try:
            records.append(PredictionRecord(
                row["sample_id"], task, row["split"], int(row["y_true"]), int(row["y_pred"]),
                float(row["confidence"]),
                tuple(float(row[column]) for column in expected[len(PREDICTION_COLUMNS):]),
            ))
        except ValueError as exc:
            raise ValueError(f"{path}:{line}: invalid numeric prediction field") from exc
    validate_predictions(records)
    return records


def save_predictions(
    path: str | Path, records: Iterable[PredictionRecord], *, overwrite: bool = False,
) -> None:
    """Publish a CSV; replacing an existing file requires explicit opt-in."""
    rows = list(records)
    validate_predictions(rows)
    target = Path(path)
    temporary_path = None
    reserved = False
    try:
        with NamedTemporaryFile(
            mode="w", dir=target.parent, suffix=".tmp", encoding="utf-8",
            newline="", delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(prediction_columns(rows[0].task))
            for row in rows:
                writer.writerow((
                    row.sample_id, row.task, row.split, row.y_true, row.y_pred, row.confidence,
                    *row.probabilities,
                ))
        if not overwrite:
            with target.open("xb"):
                reserved = True
        temporary_path.replace(target)
        reserved = False
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        if reserved:
            target.unlink(missing_ok=True)


def match_predictions(
    manifest: Iterable[ManifestRecord], predictions: Iterable[PredictionRecord], *,
    task: str, split: str,
) -> list[tuple[ManifestRecord, PredictionRecord]]:
    """Require exact coverage and return aligned pairs in manifest order."""
    manifest_rows = list(manifest)
    prediction_rows = list(predictions)
    validate_manifest(manifest_rows)
    validate_predictions(prediction_rows)
    expected = get_split_records(manifest_rows, task, split)
    if not expected:
        raise ValueError(f"No manifest rows for {task}/{split}")
    actual = {row.sample_id: row for row in prediction_rows}
    expected_ids = {row.sample_id for row in expected}
    if missing := expected_ids - actual.keys():
        raise ValueError(f"Missing predictions: {sorted(missing)}")
    if extra := actual.keys() - expected_ids:
        raise ValueError(f"Unexpected predictions: {sorted(extra)}")
    matched = []
    for record in expected:
        row = actual[record.sample_id]
        if (row.task, row.split, row.y_true) != (record.task, record.split, record.label):
            raise ValueError(f"{row.sample_id}: task, split or y_true does not match manifest")
        matched.append((record, row))
    return matched
