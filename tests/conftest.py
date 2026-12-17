import pytest

from tests.fixtures.synthetic import make_manifest


@pytest.fixture
def manifest_rows(tmp_path):
    return make_manifest(tmp_path, "ripeness")
