"""Package the reviewed foundation working tree for offline Colab upload."""

import argparse
import hashlib
import json
import platform
import subprocess
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = "tests/fixtures/platform_manifest.csv"
INVENTORY = "SNAPSHOT_MANIFEST.json"

# Freeze the Phase 04 review surface, including necessary uncommitted source.
# Adding a repository file does not automatically add it to the snapshot.
FILES = (
    ".gitattributes", ".gitignore", "AGENTS.md", "README.md",
    "pyproject.toml", "requirements.txt", "requirements-dev.txt",
    "configs/ablation.yaml", "configs/quality.yaml", "configs/ripeness.yaml",
    "data/README.md",
    "docs/contracts.md", "docs/data-collection-protocol.md", "docs/decisions.md",
    "docs/experiment_protocol.md", "docs/foundation-validation.md",
    "docs/labeling-guide.md", "docs/project-requirements.md",
    "docs/reports/README.md", "docs/task_assignments.md", "paper/README.md",
    "notebooks/P24_04_Foundation_Validation.ipynb",
    "scripts/README.md", "scripts/create_foundation_snapshot.py",
    "src/__init__.py",
    *(f"src/{package}/{filename}"
      for package in ("baselines", "data", "evaluation", "explainability", "models", "training")
      for filename in ("README.md", "__init__.py")),
    *(f"src/common/{name}.py" for name in (
        "__init__", "_validation", "artifacts", "config", "constants", "interfaces",
        "manifest", "paths", "predictions", "reproducibility", "schemas",
    )),
    "tests/__init__.py", "tests/conftest.py", "tests/fixtures/README.md",
    "tests/fixtures/__init__.py", "tests/fixtures/metadata.py", "tests/fixtures/synthetic.py",
    FIXTURE, "tests/integration/__init__.py", "tests/integration/test_contract_flow.py",
    *(f"tests/unit/{name}.py" for name in (
        "__init__", "test_artifacts", "test_config", "test_constants",
        "test_foundation_snapshot", "test_manifest",
        "test_paths", "test_predictions", "test_reproducibility",
    )),
)


def _git(root: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(root), *args])


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def collect_payloads(root: Path) -> dict[str, bytes]:
    root = root.resolve()
    indexed = _git(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
    eligible = {name.decode("utf-8") for name in indexed.split(b"\0") if name}
    missing = set(FILES) - eligible
    if missing:
        raise ValueError(f"Required snapshot files are missing or ignored: {sorted(missing)}")
    payloads = {}
    for name in sorted(FILES):
        source = root.joinpath(*PurePosixPath(name).parts)
        if any(path.is_symlink() for path in (source, *source.parents) if path != root):
            raise ValueError(f"Snapshot source contains a symlink: {name}")
        if source.resolve(strict=True) != source or not source.is_file():
            raise ValueError(f"Snapshot source is not a regular repository path: {name}")
        if not 0 <= source.stat().st_size <= 2 * 1024 * 1024:
            raise ValueError(f"Snapshot source exceeds 2 MiB: {name}")
        payloads[name] = source.read_bytes()
    return payloads


def create_snapshot(root: Path, output: Path) -> tuple[str, dict]:
    payloads = collect_payloads(root)
    manifest = {
        "schema_version": 1,
        "git_head": _git(root, "rev-parse", "HEAD").decode("ascii").strip(),
        "reference_platform": platform.system(),
        "fixture_path": FIXTURE,
        "fixture_sha256": _sha256(payloads[FIXTURE]),
        "files": [
            {"path": name, "size": len(data), "sha256": _sha256(data)}
            for name, data in payloads.items()
        ],
    }
    inventory = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    listing_path = output.with_suffix(".files.json")
    checksum_path = output.with_suffix(".sha256")
    for path in (output, listing_path, checksum_path):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Snapshot output already exists: {path}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as archive:
        for name, data in {INVENTORY: inventory, **payloads}.items():
            entry = ZipInfo(name)
            entry.compress_type = ZIP_DEFLATED
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, data)
    archive_hash = _sha256(output.read_bytes())
    with listing_path.open("xb") as stream:
        stream.write(inventory)
    with checksum_path.open("x", encoding="ascii", newline="\n") as stream:
        stream.write(f"{archive_hash}  {output.name}\n")
    return archive_hash, manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / ".phase04" / "P24_04_Foundation_Snapshot.zip",
    )
    args = parser.parse_args()
    if args.output.suffix.lower() != ".zip":
        parser.error("output must use a .zip extension")
    output = args.output.absolute()
    archive_hash, manifest = create_snapshot(ROOT, output)
    print(f"Snapshot: {output}")
    print(f"ZIP SHA-256: {archive_hash}")
    print(f"Inventory: {output.with_suffix('.files.json')}")
    print(f"Files: {len(manifest['files'])}; fixture SHA-256: {manifest['fixture_sha256']}")


if __name__ == "__main__":
    main()
