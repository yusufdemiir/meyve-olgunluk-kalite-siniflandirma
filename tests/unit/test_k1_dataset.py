"""Yükleyici sözleşmeleri ve bozuk manifestlere karşı anlamlı negatif kontroller."""

import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.data.k1.dataset import DataLoader, FruitDataset, LetterboxRGB
from src.data.k1.schema import MANIFEST_FIELDS, safe_path, write_csv


class LoaderContractTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.rows = []
        for split, count in [("train", 3), ("val", 1), ("test", 1)]:
            for i in range(count):
                a = np.zeros((4, 8, 3), dtype=np.uint8)
                a[:, :4] = [255, 0, 0]
                a[:, 4:] = [0, 0, 255]
                im = Image.fromarray(a)
                if split == "val":
                    im = im.convert("L")
                if split == "test":
                    im = im.convert("RGBA")
                name = f"{split}{i}.png"
                im.save(self.root / name)
                self.rows.append(
                    {
                        "sample_id": split + str(i),
                        "task": "quality",
                        "dataset_id": "fixture",
                        "relative_path": name,
                        "class_name": "Class_A",
                        "label": 0,
                        "group_id": "g_" + split + str(i),
                        "split": split,
                        "sha256": hashlib.sha256(
                            (self.root / name).read_bytes()
                        ).hexdigest(),
                    }
                )
        self.manifest = self.root / "manifest.csv"
        write_csv(self.manifest, self.rows, MANIFEST_FIELDS)

    def tearDown(self):
        self.tmp.cleanup()

    def ds(self, split="train", **kw):
        return FruitDataset(self.manifest, self.root, task="quality", split=split, **kw)

    def test_batch_dtype_shape_and_partial_batch(self):
        batches = list(
            DataLoader(self.ds(image_transform=LetterboxRGB((8, 8))), batch_size=2)
        )
        self.assertEqual(
            [b["image"].shape for b in batches], [(2, 3, 8, 8), (1, 3, 8, 8)]
        )
        self.assertEqual(batches[0]["image"].dtype, np.float32)
        self.assertEqual(batches[0]["label"].dtype, np.int64)
        self.assertEqual(len(set(sum([b["sample_id"] for b in batches], []))), 3)

    def test_letterbox_preserves_whole_frame_aspect(self):
        x = self.ds(image_transform=LetterboxRGB((8, 8)))[0]["image"]
        self.assertTrue(np.allclose(x[:, :2, :], 128 / 255))
        self.assertTrue(np.allclose(x[:, 6:, :], 128 / 255))
        np.testing.assert_allclose(x[:, 3, 1], [1, 0, 0])
        np.testing.assert_allclose(x[:, 3, 6], [0, 0, 1])

    def test_rgb_conversion_for_grayscale_and_rgba(self):
        for split in ["val", "test"]:
            ds = self.ds(split)
            self.assertEqual(ds.get_rgb(0).mode, "RGB")
            self.assertEqual(ds[0]["image"].shape, (3, 224, 224))

    def test_eval_rejects_random_flip_augment_and_stochastic_flag(self):
        for split in ["val", "test"]:
            for kwargs in [
                {"random_hflip": 0.5},
                {"augment": lambda im, rng: im},
                {"transform_is_stochastic": True},
            ]:
                with self.assertRaises(ValueError):
                    self.ds(split, **kwargs)

    def test_train_flip_only_and_repeated_eval_is_identical(self):
        normal = self.ds(image_transform=LetterboxRGB(None))[0]["image"]
        flipped = self.ds(image_transform=LetterboxRGB(None), random_hflip=1)[0][
            "image"
        ]
        np.testing.assert_array_equal(normal[:, :, ::-1], flipped)
        ds = self.ds("val")
        np.testing.assert_array_equal(ds[0]["image"], ds[0]["image"])

    def test_train_augmentation_rng_is_reproducible(self):
        def aug(im, rng):
            a = np.array(im)
            a[0, 0, 0] = rng.integers(0, 256)
            return Image.fromarray(a)

        a, b = self.ds(augment=aug), self.ds(augment=aug)
        a.set_epoch(3)
        b.set_epoch(3)
        np.testing.assert_array_equal(a[0]["image"], b[0]["image"])

    def test_shuffle_is_seed_and_epoch_reproducible(self):
        a, b = (
            DataLoader(self.ds(), batch_size=1, shuffle=True),
            DataLoader(self.ds(), batch_size=1, shuffle=True),
        )
        a.set_epoch(7)
        b.set_epoch(7)
        self.assertEqual([r["sample_id"] for r in a], [r["sample_id"] for r in b])

    def test_model_hook_sees_original_rgb_without_letterbox(self):
        ds = self.ds(image_transform=LetterboxRGB((99, 77)))
        self.assertEqual(
            ds.get_for_model(0, lambda im: (im.mode, im.size)), ("RGB", (8, 4))
        )

    def test_bad_custom_shape_is_rejected(self):
        with self.assertRaises(ValueError):
            self.ds(image_transform=lambda im: np.zeros((8, 8)))[0]

    def test_unsafe_relative_path_and_external_symlink_rejected(self):
        for p in ["../outside.jpg", "/etc/passwd", "dir\\file.jpg"]:
            with self.assertRaises(ValueError):
                safe_path(self.root, p)
        link = self.root / "external"
        link.symlink_to(self.root.parent)
        with self.assertRaises(ValueError):
            safe_path(self.root, "external/any.jpg")
