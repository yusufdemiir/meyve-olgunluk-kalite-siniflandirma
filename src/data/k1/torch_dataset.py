"""İsteğe bağlı gerçek PyTorch adaptörü. Ağırlık indirmez, eğitim yapmaz."""

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .dataset import FruitDataset
from .dataset import LetterboxRGB as LetterboxRGB


class TorchFruitDataset(FruitDataset, Dataset):
    """FruitDataset parametreleri/geçerli bölüm korumaları aynen geçerlidir.

    image_transform RGB PIL alır; sonlu 3×H×W NumPy veya CPU tensor döndürür.
    Model preprocess doğrudan verilir: önce varsayılan letterbox uygulanmaz.
    Rastgele dış callable train dışında yasaktır ve doğru beyan edilmelidir.
    """

    def __getitem__(self, index):
        row = self.records[index]
        value = self.image_transform(self._prepare_rgb(index))
        if isinstance(value, torch.Tensor):
            if value.device.type != "cpu":
                raise ValueError("Dataset dönüşümü CPU tensor döndürmeli")
            image = value.detach().to(dtype=torch.float32).contiguous()
        else:
            array = np.array(value, dtype=np.float32, order="C", copy=True)
            image = torch.from_numpy(array)
        if image.ndim != 3 or image.shape[0] != 3 or not torch.isfinite(image).all():
            raise ValueError("image_transform sonlu 3×H×W çıktı döndürmeli")
        return {
            "image": image,
            "label": torch.tensor(int(row["label"]), dtype=torch.int64),
            "sample_id": row["sample_id"],
        }


def make_torch_loader(
    dataset, *, batch_size=32, shuffle=False, seed=42, num_workers=0, drop_last=False
):
    """Gerçek torch.utils.data.DataLoader; varsayılan tek CPU işlemi.

    set_epoch(epoch) dataset üzerinde çağrılır. num_workers>0 için callable'lar
    pickle edilebilir olmalı; persistent_workers kullanılmaz. Dış preprocess'in
    gizli rastgeleliği denetlenemez. Eval için deterministik preprocess gerekir.
    """
    generator = torch.Generator().manual_seed(int(seed))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=num_workers,
        drop_last=drop_last,
    )
