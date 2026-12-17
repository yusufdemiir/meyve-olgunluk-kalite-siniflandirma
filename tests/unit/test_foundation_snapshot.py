"""Exercise the notebook's ZIP verifier without a Colab runtime."""

import hashlib
import io
import json
import stat
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import pytest

_NOTEBOOK = Path(__file__).resolve().parents[2] / "notebooks/P24_04_Foundation_Validation.ipynb"


@pytest.fixture(scope="module")
def verifier():
    notebook = json.loads(_NOTEBOOK.read_text(encoding="utf-8"))
    cell = next(cell for cell in notebook["cells"] if cell["id"] == "p24-archive")
    namespace = {}
    exec(compile("".join(cell["source"]), str(_NOTEBOOK), "exec"), namespace)
    return namespace


def make_archive(verifier, additions=(), *, wrong_inventory=False):
    digest = verifier["sha256"]
    fixture = verifier["FIXTURE_PATH"]
    sources = {name: b"synthetic" for name in verifier["ROOT_FILES"] | {fixture}}
    inventory = {
        "schema_version": 1,
        "reference_platform": "Windows",
        "fixture_path": fixture,
        "fixture_sha256": digest(sources[fixture]),
        "files": [
            {"path": name, "size": len(data), "sha256": digest(data)}
            for name, data in sources.items()
        ],
    }
    if wrong_inventory:
        inventory["files"][0]["sha256"] = "0" * 64
    output = io.BytesIO()
    with ZipFile(output, "w") as archive:
        archive.writestr(verifier["INVENTORY"], json.dumps(inventory))
        for name, data in sources.items():
            archive.writestr(name, data)
        for name, data in additions:
            archive.writestr(name, data)
    return output.getvalue()


def test_verified_extraction_keeps_windows_fixture_bytes(verifier, tmp_path):
    payload = make_archive(verifier)
    destination = tmp_path / "repository"
    inventory = verifier["extract_snapshot"](
        payload, hashlib.sha256(payload).hexdigest(), destination,
    )
    assert hashlib.sha256((destination / verifier["FIXTURE_PATH"]).read_bytes()).hexdigest() == (
        inventory["fixture_sha256"]
    )


@pytest.mark.parametrize(("failure", "message"), [
    ("wrong_zip_hash", "ZIP SHA-256"),
    ("wrong_inventory", "inventory mismatch"),
    ("traversal", "Unsafe ZIP member"),
    ("weights", "Unsafe ZIP member"),
    ("credential", "Unsafe ZIP member"),
    ("symlink", "Unsupported ZIP member"),
    ("case_collision", "Duplicate ZIP path"),
    ("directory_collision", "conflicts with a directory"),
])
def test_archive_rejected_before_extraction(verifier, tmp_path, failure, message):
    additions = {
        "traversal": [("src/../../escape.py", b"escape")],
        "weights": [("src/model.pt", b"weights")],
        "credential": [("configs/.env", b"secret")],
        "case_collision": [("tests/fixtures/PLATFORM_MANIFEST.csv", b"duplicate")],
        "directory_collision": [("src/module.py", b"file"), ("src/module.py/child.py", b"child")],
    }.get(failure, [])
    if failure == "symlink":
        link = ZipInfo("src/link.py")
        link.create_system = 3
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        additions = [(link, b"outside")]
    payload = make_archive(verifier, additions, wrong_inventory=failure == "wrong_inventory")
    expected_hash = "0" * 64 if failure == "wrong_zip_hash" else hashlib.sha256(payload).hexdigest()
    destination = tmp_path / "untouched"
    with pytest.raises(ValueError, match=message):
        verifier["extract_snapshot"](payload, expected_hash, destination)
    assert not destination.exists()
