"""Canonical identifiers and experiment settings."""

from types import MappingProxyType

CLASS_MAPPING = MappingProxyType({
    "ripeness": MappingProxyType({"Unripe": 0, "Half_Ripe": 1, "Ripe": 2, "Overripe": 3}),
    "quality": MappingProxyType({"Class_A": 0, "Class_B": 1, "Defect": 2}),
})
TASKS = ("ripeness", "quality")
SPLITS = ("train", "val", "test")
SPLIT_SEED = 42
TRAINING_SEEDS = (42, 123, 3407)
REFERENCE_RESOLUTION = 224
ABLATION_RESOLUTIONS = (128, 224, 384)
SELECTION_METRIC = "macro_f1"
MAX_TRAINING_DURATION_SECONDS = 4 * 60 * 60
REFERENCE_ARCHITECTURE = "efficientnet_b0"
PROBABILITY_TOLERANCE = 1e-6


def get_class_mapping(task: str) -> dict[str, int]:
    """Return an independent copy for serialization and model construction."""
    if task not in TASKS:
        raise ValueError(f"Unknown task: {task!r}")
    return dict(CLASS_MAPPING[task])


def get_class_names(task: str) -> tuple[str, ...]:
    mapping = get_class_mapping(task)
    return tuple(sorted(mapping, key=mapping.__getitem__))


def get_num_classes(task: str) -> int:
    return len(get_class_mapping(task))


def get_label(task: str, class_name: str) -> int:
    mapping = get_class_mapping(task)
    if not isinstance(class_name, str) or class_name not in mapping:
        raise ValueError(f"Unknown class for {task}: {class_name!r}")
    return mapping[class_name]


def get_class_name(task: str, label: int) -> str:
    names = get_class_names(task)
    if type(label) is not int or not 0 <= label < len(names):
        raise ValueError(f"Invalid class index for {task}: {label!r}")
    return names[label]


def validate_class_mapping(task: str, mapping: object) -> None:
    expected = get_class_mapping(task)
    if (
        not isinstance(mapping, dict)
        or mapping != expected
        or any(type(index) is not int for index in mapping.values())
    ):
        raise ValueError(f"class_mapping must match the central mapping for {task}")
