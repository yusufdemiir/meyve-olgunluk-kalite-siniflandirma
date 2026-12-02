"""Load Phase 03 YAML plans and gate training on resolved parameters."""

from pathlib import Path

from ._validation import require_text
from .constants import (
    ABLATION_RESOLUTIONS,
    MAX_TRAINING_DURATION_SECONDS,
    REFERENCE_ARCHITECTURE,
    REFERENCE_RESOLUTION,
    SELECTION_METRIC,
    SPLIT_SEED,
    TRAINING_SEEDS,
    get_num_classes,
    validate_class_mapping,
)
from .paths import validate_relative_path

_PILOT_FIELDS = frozenset({
    "learning_rate", "batch_size", "epochs", "optimizer",
    "early_stopping", "freeze_policy", "augmentation", "preprocessing",
})
_FIXED_FIELDS = {
    "split_seed": SPLIT_SEED,
    "selection_metric": SELECTION_METRIC,
    "max_training_duration_seconds": MAX_TRAINING_DURATION_SECONDS,
    "model_architecture": REFERENCE_ARCHITECTURE,
}
_REQUIRED = set(_FIXED_FIELDS) | {
    "task", "dataset_version", "data_root", "manifest_path", "output_root",
    "input_resolution", "training_seeds", "training",
}


def load_config(path: str | Path) -> dict:
    """Use the existing PyYAML dependency; other contract modules need no YAML."""
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required to load a P24 YAML configuration") from exc
    with Path(path).open(encoding="utf-8") as stream:
        try:
            config = yaml.safe_load(stream)
        except yaml.YAMLError as exc:
            raise ValueError(f"{path}: invalid or unsafe YAML") from exc
    validate_config(config)
    return config


def _require_int_list(value: object, expected: tuple[int, ...], field: str) -> None:
    if (
        not isinstance(value, list)
        or any(type(item) is not int for item in value)
        or tuple(value) != expected
    ):
        raise ValueError(f"{field} must be {list(expected)}")


def validate_config(config: dict) -> None:
    if not isinstance(config, dict) or not all(isinstance(key, str) for key in config):
        raise ValueError("Configuration must be an object with string keys")
    if missing := _REQUIRED - config.keys():
        raise ValueError(f"Missing configuration fields: {sorted(missing)}")
    if unknown := config.keys() - _REQUIRED - {"class_mapping", "ablation_resolutions"}:
        raise ValueError(f"Unknown configuration fields: {sorted(unknown)}")
    task = config["task"]
    get_num_classes(task)
    if "class_mapping" in config:
        validate_class_mapping(task, config["class_mapping"])
    for field, expected in _FIXED_FIELDS.items():
        value = config[field]
        if type(value) is not type(expected) or value != expected:
            raise ValueError(f"{field} must be {expected!r}")
    _require_int_list(config["training_seeds"], TRAINING_SEEDS, "training_seeds")

    allowed = (REFERENCE_RESOLUTION,)
    if "ablation_resolutions" in config:
        if task != "quality":
            raise ValueError("Ablation is available only for quality")
        _require_int_list(config["ablation_resolutions"], ABLATION_RESOLUTIONS, "ablation_resolutions")
        allowed = ABLATION_RESOLUTIONS
    size = config["input_resolution"]
    if type(size) is not int or size not in allowed:
        raise ValueError(f"input_resolution must be one of {allowed}")
    for field in ("data_root", "output_root"):
        require_text(config[field], field)
    validate_relative_path(config["manifest_path"])
    if config["dataset_version"] is not None:
        require_text(config["dataset_version"], "dataset_version")
    training = config["training"]
    if not isinstance(training, dict) or training.keys() != _PILOT_FIELDS:
        raise ValueError(f"training must define exactly these fields: {sorted(_PILOT_FIELDS)}")


def validate_training_config(config: dict) -> None:
    """Check a resolved plan before training; K1 data approval is a separate gate."""
    import math

    validate_config(config)
    training = config["training"]
    pending = sorted(field for field, value in training.items() if value is None)
    if config["dataset_version"] is None:
        pending.insert(0, "dataset_version")
    if pending:
        raise ValueError(f"Training configuration is pending: {', '.join(pending)}")
    for field in ("batch_size", "epochs"):
        value = training[field]
        if type(value) is not int or value < 1:
            raise ValueError(f"{field} must be a positive integer")
    rate = training["learning_rate"]
    if type(rate) not in (int, float) or rate <= 0 or not math.isfinite(rate):
        raise ValueError("learning_rate must be finite and positive")
    for field in ("optimizer", "early_stopping", "freeze_policy", "augmentation", "preprocessing"):
        value = training[field]
        if not isinstance(value, dict) or not value:
            raise ValueError(f"{field} must specify a nonempty policy object")
