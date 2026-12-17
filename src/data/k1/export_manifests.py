"""Derive task manifests from the published K1 CSV without changing its split."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

from src.common.constants import TASKS
from src.common.manifest import validate_manifest
from src.common.schemas import MANIFEST_COLUMNS, ManifestRecord


def export_task_manifests(
    source: Path,
    output_dir: Path,
    *,
    expected_sha256: str,
) -> dict:
    source_bytes = source.read_bytes()
    source_sha256 = hashlib.sha256(source_bytes).hexdigest()
    if source_sha256 != expected_sha256:
        raise ValueError(f"K1 manifest SHA-256 mismatch: {source_sha256}")

    reader = csv.DictReader(io.StringIO(source_bytes.decode("utf-8"), newline=""))
    if reader.fieldnames != list(MANIFEST_COLUMNS):
        raise ValueError("Unexpected K1 manifest header")

    task_rows = {task: [] for task in TASKS}
    sample_ids = set()
    for row in reader:
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"Malformed K1 manifest row at line {reader.line_num}")
        if row["task"] not in task_rows:
            raise ValueError(f"Unknown task at line {reader.line_num}: {row['task']}")
        sample_id = row["sample_id"]
        if sample_id in sample_ids:
            raise ValueError(f"Duplicate sample_id: {sample_id}")
        sample_ids.add(sample_id)
        task = row["task"]
        # Qualify the original key without changing the group membership.
        task_rows[task].append(row | {"group_id": f"{task}:{row['group_id']}"})

    for rows in task_rows.values():
        records = [
            ManifestRecord(**(row | {"label": int(row["label"])})) for row in rows
        ]
        validate_manifest(records, final=True)

    output_dir.mkdir(parents=True, exist_ok=False)
    exports = {}
    for task, rows in task_rows.items():
        output_path = output_dir / f"{task}.csv"
        with output_path.open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=MANIFEST_COLUMNS, lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)
        exports[task] = {
            "file": output_path.name,
            "records": len(rows),
            "sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
        }
    report = {"source_sha256": source_sha256, "manifests": exports}
    with (output_dir / "manifest_hashes.json").open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument(
        "--output-dir", required=True, type=Path, help="A new directory"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            export_task_manifests(
                args.manifest,
                args.output_dir,
                expected_sha256=args.manifest_sha256,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
