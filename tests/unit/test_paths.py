import pytest

from src.common.paths import DATA_ROOT_ENV, resolve_data_root, resolve_under_root


@pytest.mark.parametrize("path", [
    "../outside", "nested/../../outside", "/absolute", "C:relative", "C:/absolute",
    r"dir\file", "//server/share", "nested//file", "nested/./file", "AUX.jpg",
    "nested/a.", "file:stream", "nested/a\0.txt",
])
def test_reject_nonportable_paths(tmp_path, path):
    with pytest.raises(ValueError, match="Unsafe relative path"):
        resolve_under_root(tmp_path, path)


def test_containment_resolves_existing_symlink(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    try:
        (root / "link").symlink_to(outside, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"Symlink creation unavailable: {exc}")
    with pytest.raises(ValueError, match="escapes"):
        resolve_under_root(root, "link/file.png")


def test_data_root_precedence(tmp_path, monkeypatch):
    monkeypatch.delenv(DATA_ROOT_ENV, raising=False)
    assert resolve_data_root(config="data", repository_root=tmp_path) == tmp_path / "data"
    monkeypatch.setenv(DATA_ROOT_ENV, str(tmp_path / "env"))
    assert resolve_data_root(config="data", repository_root=tmp_path) == tmp_path / "env"
    assert resolve_data_root(cli=tmp_path / "cli", repository_root=tmp_path) == tmp_path / "cli"
