"""Bağımsız NumPy Dataset/DataLoader. PyTorch/ortak ekip API'si gerektirmez.
Dosyaları değiştirmez. Varsayılan dönüşüm: en-boy koruyan resize + letterbox.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .schema import CLASS_MAPPING, SPLITS, check_record, read_csv, safe_path


@dataclass(frozen=True)
class LetterboxRGB:
    """size=(H,W), None ise özgün boyut. float32 CHW; varsayılan aralık[0,1]."""

    size: tuple[int, int] | None = (224, 224)
    fill: tuple[int, int, int] = (128, 128, 128)
    mean: tuple[float, float, float] | None = None
    std: tuple[float, float, float] | None = None

    def __post_init__(self):
        if self.size is not None and (len(self.size) != 2 or min(self.size) <= 0):
            raise ValueError("size pozitif (H,W) olmalı")
        if (self.mean is None) != (self.std is None):
            raise ValueError("mean ve std birlikte verilmeli")
        if self.std is not None and (
            len(self.std) != 3 or len(self.mean) != 3 or min(self.std) <= 0
        ):
            raise ValueError("RGB mean/std üç elemanlı ve std pozitif olmalı")

    def __call__(self, image):
        im = image.convert("RGB")
        if self.size is not None:
            height, width = self.size
            scale = min(width / im.width, height / im.height)
            resized = (
                max(1, min(width, round(im.width * scale))),
                max(1, min(height, round(im.height * scale))),
            )
            im = im.resize(resized, Image.Resampling.BILINEAR)
            canvas = Image.new("RGB", (width, height), self.fill)
            canvas.paste(im, ((width - im.width) // 2, (height - im.height) // 2))
            im = canvas
        x = np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / np.float32(255)
        if self.mean is not None:
            x = (
                x - np.asarray(self.mean, dtype=np.float32)[:, None, None]
            ) / np.asarray(self.std, dtype=np.float32)[:, None, None]
        return np.ascontiguousarray(x, dtype=np.float32)


class FruitDataset:
    """Map-style protokol: len, __getitem__, set_epoch.

    Öğe: {'image': float32[3,H,W], 'label': np.int64, 'sample_id': str}.
    augment(PIL_RGB, np.random.Generator)->PIL yalnız train'de kabul edilir.
    image_transform(PIL_RGB)->NumPy CHW: modele özgü deterministik dönüşüm.
    Keyfi bir dış callable'ın rastgeleliğini otomatik tespit edemeyiz; bunu
    transform_is_stochastic ile doğru beyan etmek entegrasyonu yapanın görevidir.
    get_rgb/get_for_model özgün RGB'ye doğrudan erişim sağlar (SVM/CLIP).
    """

    def __init__(
        self,
        manifest,
        data_root,
        *,
        task,
        split,
        image_transform=None,
        augment=None,
        random_hflip=0.0,
        seed=42,
        transform_is_stochastic=False,
    ):
        if task not in CLASS_MAPPING or split not in SPLITS:
            raise ValueError("Geçersiz task veya split")
        if not 0 <= random_hflip <= 1:
            raise ValueError("random_hflip [0,1] olmalı")
        if split != "train" and (
            augment is not None or random_hflip > 0 or transform_is_stochastic
        ):
            raise ValueError("Rastgele veri artırma yalnız train için kullanılabilir")
        allrows = read_csv(manifest)
        for row in allrows:
            check_record(row)
        self.records = sorted(
            [r for r in allrows if r["task"] == task and r["split"] == split],
            key=lambda r: r["sample_id"],
        )
        if not self.records:
            raise ValueError("Seçilen task/split boş")
        self.data_root = Path(data_root).resolve()
        self.task, self.split = task, split
        self.image_transform = (
            image_transform if image_transform is not None else LetterboxRGB()
        )
        self.augment, self.random_hflip = augment, float(random_hflip)
        self.seed, self.epoch = int(seed), 0
        for r in self.records:
            safe_path(self.data_root, r["relative_path"])

    def __len__(self):
        return len(self.records)

    def set_epoch(self, epoch):
        if int(epoch) < 0:
            raise ValueError("epoch negatif olamaz")
        self.epoch = int(epoch)

    def get_rgb(self, index):
        """Özgün tam çerçeve RGB PIL kopyası; resize/augment/normalizasyon yok."""
        path = safe_path(self.data_root, self.records[index]["relative_path"])
        with Image.open(path) as im:
            im.load()
            return im.convert("RGB").copy()

    def get_for_model(self, index, preprocess: Callable):
        """SVM/CLIP kendi preprocess işlevinin sonucunu aynen döndürür.
        Bu yol bilerek varsayılan letterbox/normalizasyonu araya sokmaz.
        preprocess modeli kullanıcı/ekip sağlar; paket ağırlık indirmez.
        """
        return preprocess(self.get_rgb(index))

    def _prepare_rgb(self, index):
        """Paylaşılan okuma ve yalnız train artırması; kaynak dosyaya yazmaz."""
        im = self.get_rgb(index)
        rng = np.random.default_rng(
            np.random.SeedSequence([self.seed, self.epoch, index])
        )
        if self.split == "train":
            if self.random_hflip and rng.random() < self.random_hflip:
                im = ImageOps.mirror(im)
            if self.augment is not None:
                im = self.augment(im, rng)
                if not isinstance(im, Image.Image):
                    raise TypeError("augment RGB PIL döndürmeli")
                im = im.convert("RGB")
        return im

    def __getitem__(self, index):
        r = self.records[index]
        x = np.asarray(self.image_transform(self._prepare_rgb(index)), dtype=np.float32)
        if x.ndim != 3 or x.shape[0] != 3 or not np.isfinite(x).all():
            raise ValueError("image_transform sonlu CHW float32 ve3kanal döndürmeli")
        return {
            "image": np.ascontiguousarray(x),
            "label": np.int64(r["label"]),
            "sample_id": r["sample_id"],
        }


class DataLoader:
    """Basit tek işlemli NumPy batch yükleyici. PyTorch sınıfı değildir.
    Batch: image[N,3,H,W] float32; label[N] int64; sample_id list[str].
    Farklı boyutlu çıktılar için aynı targetsize/deterministik preprocess gerekir.
    """

    def __init__(
        self, dataset, *, batch_size=32, shuffle=False, drop_last=False, seed=42
    ):
        if int(batch_size) != batch_size or batch_size <= 0:
            raise ValueError("batch_size pozitif tamsayı olmalı")
        self.dataset, self.batch_size = dataset, int(batch_size)
        self.shuffle, self.drop_last, self.seed = (
            bool(shuffle),
            bool(drop_last),
            int(seed),
        )

    def __len__(self):
        n = len(self.dataset)
        return (
            n // self.batch_size
            if self.drop_last
            else (n + self.batch_size - 1) // self.batch_size
        )

    def set_epoch(self, epoch):
        self.dataset.set_epoch(epoch)

    def __iter__(self):
        indices = np.arange(len(self.dataset))
        if self.shuffle:
            rng = np.random.default_rng(
                np.random.SeedSequence([self.seed, self.dataset.epoch])
            )
            rng.shuffle(indices)
        for start in range(0, len(indices), self.batch_size):
            chunk = indices[start : start + self.batch_size]
            if len(chunk) < self.batch_size and self.drop_last:
                continue
            items = [self.dataset[int(i)] for i in chunk]
            if len({x["image"].shape for x in items}) != 1:
                raise ValueError(
                    "Batch boyutları farklı; LetterboxRGB(size=(H,W)) kullanın"
                )
            yield {
                "image": np.stack([r["image"] for r in items]).astype(
                    np.float32, copy=False
                ),
                "label": np.asarray([r["label"] for r in items], dtype=np.int64),
                "sample_id": [r["sample_id"] for r in items],
            }
