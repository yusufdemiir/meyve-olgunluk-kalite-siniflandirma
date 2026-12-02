"""Resolve portable paths without trusting manifest or artifact inputs."""

import os
import re
from pathlib import Path, PureWindowsPath

DATA_ROOT_ENV = "P24_DATA_ROOT"
_RESERVED = re.compile(r"CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[1-9¹²³]", re.I)
_UNPORTABLE = re.compile(r'[<>:"\\|?*\x00-\x1f]')


def validate_relative_path(value: str) -> None:
    """Require a portable POSIX relative path even on Windows."""
    if not isinstance(value, str) or not value:
        raise ValueError(f"Expected relative path: {value!r}")
    parts = value.split("/")
    if PureWindowsPath(value).drive or any(
        not part
        or part in (".", "..")
        or part.endswith((" ", "."))
        or _UNPORTABLE.search(part)
        or _RESERVED.fullmatch(part.partition(".")[0].rstrip())
        for part in parts
    ):
        raise ValueError(f"Unsafe relative path: {value!r}")


def resolve_under_root(root: str | Path, relative_path: str) -> Path:
    """Resolve existing links before checking containment, even for absent files."""
    validate_relative_path(relative_path)
    root = Path(root).resolve()
    path = (root / relative_path).resolve()
    if not path.is_relative_to(root) or path == root:
        raise ValueError(f"Path escapes its root: {relative_path!r}")
    return path


def resolve_data_root(
    *, cli: str | Path | None = None, config: str | Path | None = None,
    repository_root: str | Path,
) -> Path:
    """Use CLI, then P24_DATA_ROOT, then config.

    Relative CLI/environment paths use the working directory. Relative
    config paths use the explicit repository root.
    """
    setting = cli if cli is not None else os.getenv(DATA_ROOT_ENV)
    if setting is not None:
        if isinstance(setting, str) and not setting.strip():
            raise ValueError("Data root cannot be blank")
        return Path(setting).expanduser().resolve()
    if config is None or (isinstance(config, str) and not config.strip()):
        raise ValueError("Specify a data root via CLI, P24_DATA_ROOT or config")
    return (Path(repository_root) / Path(config).expanduser()).resolve()
