import random

import pytest

from src.common.reproducibility import seed_everything


def test_seed_python_without_optional_backends():
    seed_everything(42, use_numpy=False, use_torch=False)
    first = random.random()
    seed_everything(42, use_numpy=False, use_torch=False)
    assert random.random() == first


def test_seed_numpy():
    np = pytest.importorskip("numpy")
    seed_everything(42, use_torch=False)
    first = np.random.rand(4)
    seed_everything(42, use_torch=False)
    assert (np.random.rand(4) == first).all()


def test_seed_torch_cpu_and_deterministic_toggle():
    torch = pytest.importorskip("torch")
    try:
        seed_everything(42, deterministic=True, use_numpy=False)
        first = torch.rand(4)
        assert torch.are_deterministic_algorithms_enabled()
        seed_everything(42, use_numpy=False)
        assert not torch.are_deterministic_algorithms_enabled()
        assert torch.equal(torch.rand(4), first)
    finally:
        torch.use_deterministic_algorithms(False)


@pytest.mark.parametrize("seed", [True, -1, 2**32, 1.0])
def test_invalid_seed(seed):
    with pytest.raises(ValueError, match="Seed"):
        seed_everything(seed, use_numpy=False, use_torch=False)
