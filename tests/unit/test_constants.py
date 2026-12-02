import pytest

from src.common.constants import (
    CLASS_MAPPING,
    get_class_mapping,
    get_class_name,
    get_class_names,
    get_label,
    get_num_classes,
)


@pytest.mark.parametrize(("task", "names"), [
    ("ripeness", ("Unripe", "Half_Ripe", "Ripe", "Overripe")),
    ("quality", ("Class_A", "Class_B", "Defect")),
])
def test_canonical_indices(task, names):
    assert get_num_classes(task) == len(names)
    assert get_class_names(task) == names
    for index, name in enumerate(names):
        assert get_label(task, name) == index
        assert get_class_name(task, index) == name


def test_mapping_isolation():
    mapping = get_class_mapping("ripeness")
    mapping["Unripe"] = 99
    assert get_label("ripeness", "Unripe") == 0
    with pytest.raises(TypeError):
        CLASS_MAPPING["ripeness"]["Unripe"] = 99


@pytest.mark.parametrize("label", [-1, 4, True, 1.0, "1"])
def test_invalid_label(label):
    with pytest.raises(ValueError, match="class index"):
        get_class_name("ripeness", label)


def test_unknown_task_and_class():
    with pytest.raises(ValueError, match="Unknown task"):
        get_class_mapping("banana")
    with pytest.raises(ValueError, match="Unknown class"):
        get_label("quality", "Ripe")
