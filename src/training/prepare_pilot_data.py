"""Prepare frozen K1 task train/validation files from the published ZIP."""

import argparse
import shutil
from pathlib import Path
from zipfile import ZipFile

from src.common._validation import file_sha256
from src.common.constants import TASKS
from src.common.manifest import load_manifest, validate_manifest_files
from src.common.paths import resolve_under_root
from src.data.k1.export_manifests import export_task_manifests
from src.training.pilot import MANIFEST_HASHES


RELEASE_URL = "https://github.com/yusufdemiir/meyve-olgunluk-kalite-siniflandirma/releases/download/k1-veri-v1/K1_paylasim.zip"
ZIP_HASH = "db493c0664f964985f0a2e8aba72ac24a170f6e1fd52a23a1cbd9ae2ee3df033"
SOURCE_HASH = "89b290723302f399a85b1b3e09a693ddda4c7d2915eb2e8b4f47d9c55e221783"
IMAGE_PREFIX = "K1_paylasim/data/kullanilacak_veriler/"
SOURCE_MANIFEST = "K1_paylasim/k1_teslim_adayi/manifest.csv"


def prepare(archive: Path, data_root: Path, task: str = "quality") -> None:
    expected_hash = MANIFEST_HASHES[task]
    if file_sha256(archive) != ZIP_HASH:
        raise ValueError("Release ZIP SHA-256 mismatch")
    data_root.mkdir(parents=True, exist_ok=False)
    with ZipFile(archive) as package:
        manifest = data_root / "source_manifest.csv"
        manifest.write_bytes(package.read(SOURCE_MANIFEST))
        export_task_manifests(manifest, data_root / "splits", expected_sha256=SOURCE_HASH)
        task_manifest = data_root / "splits" / f"{task}.csv"
        if file_sha256(task_manifest) != expected_hash:
            raise ValueError(f"Approved {task} manifest mismatch")
        records = [record for record in load_manifest(task_manifest) if record.split in ("train", "val")]
        for record in records:
            target = resolve_under_root(data_root, record.relative_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            with package.open(IMAGE_PREFIX + record.relative_path) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)
        validate_manifest_files(records, data_root, verify_hashes=True)
    print(f"Verified {len(records)} {task} train/val records; test images were not extracted.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--task", choices=TASKS, default="quality")
    args = parser.parse_args()
    prepare(args.archive, args.data_root, args.task)
