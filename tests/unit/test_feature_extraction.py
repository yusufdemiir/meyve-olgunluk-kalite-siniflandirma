from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from src.baselines.feature_extraction import (
    extract_dataset_features,
    extract_features,
    hsv_histogram,
    lbp_histogram,
    resize_rgb,
)


def test_hsv_uses_rgb_and_normalizes_channels_separately():
    rgb = np.asarray([[[255, 0, 0], [0, 0, 255]]], dtype=np.uint8)
    features = hsv_histogram(rgb)

    assert features.shape == (50,)
    assert features.dtype == np.float32
    expected_hue = np.zeros(18, dtype=np.float32)
    expected_hue[[0, 12]] = 0.5
    np.testing.assert_array_equal(features[:18], expected_hue)
    np.testing.assert_array_equal(features[[33, 49]], [1, 1])
    np.testing.assert_allclose([part.sum() for part in np.split(features, [18, 34])], 1)


def test_uniform_lbp_normalization():
    rgb = np.full((20, 20, 3), 127, dtype=np.uint8)
    features = lbp_histogram(rgb)

    assert features.shape == (10,)
    assert features.dtype == np.float32
    assert np.isfinite(features).all()
    assert features[8] == pytest.approx(18 * 18 / 400)
    assert features.sum() == pytest.approx(1)


@pytest.mark.parametrize(
    ("shape", "resized_shape"),
    [((256, 384), (171, 256)), ((1024, 1024), (256, 256)), ((120, 60), (256, 128))],
)
def test_combined_features_keep_aspect_ratio_size_and_determinism(shape, resized_shape):
    rgb = np.random.default_rng(42).integers(0, 256, size=(*shape, 3), dtype=np.uint8)
    assert resize_rgb(rgb).shape == (*resized_shape, 3)

    features = extract_features(rgb)
    assert features.shape == (60,)
    assert features.dtype == np.float32
    assert np.isfinite(features).all()
    np.testing.assert_allclose(
        [part.sum() for part in np.split(features, [18, 34, 50])], 1, atol=1e-6,
    )
    np.testing.assert_array_equal(features, extract_features(rgb))


def test_dataset_features_stay_aligned_with_manifest_rows():
    records = [
        {"sample_id": "z", "task": "quality", "split": "train", "label": "2", "group_id": "g2"},
        {"sample_id": "a", "task": "quality", "split": "train", "label": "0", "group_id": "g1"},
    ]
    images = [Image.new("RGB", (12, 8), "blue"), Image.new("RGB", (8, 12), "red")]
    dataset = SimpleNamespace(records=records, get_rgb=images.__getitem__)

    result = extract_dataset_features(dataset)
    for key in ("sample_id", "task", "split", "group_id"):
        assert result[key].tolist() == [row[key] for row in records]
    assert result["label"].tolist() == [2, 0]
    assert result["label"].dtype == np.int64
    assert result["features"].shape == (2, 60)
    for index, image in enumerate(images):
        np.testing.assert_array_equal(result["features"][index], extract_features(image))
