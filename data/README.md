# Veri envanteri ve erişim

Yetkili Google Drive kök klasör ID'si `1eDvm3HzbEIe0T0qmRNIETw3HElt1IdSb`. Ham arşivler bu kökün altındaki `data/raw/` dizinindedir. Önceki Colab çalışmasında iki arşivin MD5 bütünlüğü doğrulandı. K1 her yeni hazırlamada doğrulamayı tekrarlar. Arşivler, büyük veri dosyaları ve Google hesap kimlik doğrulama bilgileri Git'e eklenmez.

| Görev | Kaynak ve lisans | Drive arşivi ve File ID | Beklenen MD5 | Kullanılacak iç arşiv |
|---|---|---|---|---|
| `ripeness` | [BananaID v1](https://data.mendeley.com/datasets/h6n5srjjyw/1), DOI `10.17632/h6n5srjjyw.1`, CC BY 4.0 | `BananaID_v1.zip`, `1P4koM5Ap0Vp5KhyrBjwcGf2HcSb2yrXI` | `8a36c4a2d3a4d1a2b100064108cb2a9b` | `Banana Ripeness Dataset.zip`. Diğer üç iç arşiv kapsam dışı. |
| `quality` | [Banana and Guava Quality v2](https://data.mendeley.com/datasets/56td5w4wz2/2), DOI `10.17632/56td5w4wz2.2`, CC BY 4.0. [İlgili makale](https://doi.org/10.1016/j.dib.2024.111025) | `Banana_Guava_Quality_v2.zip`, `1jwOInwDHvHll8WAL8Hu-XYpvs5MrMJJv` | `f3e703c2936996c776a56d29922812b2` | `Fruits_Data.zip`. Yalnız muz. |

## Önceki ham veri analizi

| Görev | Görüntü sayısı ve çözünürlük | Ham sınıf dağılımı | Diğer bulgular |
|---|---|---|---|
| `ripeness` | 1960 muz, 384 × 256 | Unripe 408, Half_Ripe 488, Ripe 616, Overripe 448 | Beş çeşit, dört çekim açısı, 0 bozuk görüntü, 0 birebir tekrar. Aynı evrede dört açılı 490 aday grup ve evreler arasında 165 aday çeşit-numara grubu var. Bunların 85'inde aynı numara dört evrede de görülüyor. Bazı görüntüler tarih damgalı. |
| `quality` | 1203 muz, 545 guava, 1024 × 1024 | Class_A 510, Class_B 290, Defect 403 | 0 bozuk görüntü. Farklı etiketli 38 birebir aynı muz görüntüsü çifti içinde 76 görüntü var. |

Çelişkili 76 görüntü dışlandıktan sonra kalite için beklenen dağılım Class_A 495, Class_B 252 ve Defect 380 olmak üzere 1127 görüntüdür. Toplam 3163 ham muz görüntüsünden beklenen 3087 çalışma adayı kalır. Manuel inceleme aday sayısını değiştirebilir. Split boyutları K1 doğrulamasından sonra raporlanır.

Kalite kaynağının katalog açıklaması iki meyve için toplam 1738 görüntü bildiriyor. Önceki arşiv envanteri 1203 + 545 = 1748 gösteriyor. K1 bu katalog-arşiv farkını yeniden sayarak veri raporunda belgelemelidir. P24 kapsamı muz alt kümesiyle sınırlıdır. [Mendeley Data açıklaması](https://data.mendeley.com/datasets/56td5w4wz2/2)

Ham dosyalar yerinde korunur. Çalışma dosyaları ve veri kökü [teknik sözleşmeye](../docs/contracts.md), bütünlük ve sızıntı kontrolleri [hazırlama protokolüne](../docs/data-collection-protocol.md) tabidir. Bildiride veri setlerine atıf yapın ve uygulanan dönüşümleri belirtin.

## Ekip paylaşım düzeni

Drive hedef ağacı aşağıdaki gibidir. Erişim, her ekip üyesinin kendi Google hesabıyla yetkilendirilmesini gerektirir. [P24 Google Drive kökü](https://drive.google.com/drive/folders/1eDvm3HzbEIe0T0qmRNIETw3HElt1IdSb)

```text
data/raw/
data/processed/
data/splits/
results/
reports/
figures/
paper/
```

K1 her dondurulmuş görev manifestinin `data/splits/` içindeki kesin konumunu, dosyanın SHA-256 değerini ve veri sürümünü yayımlar. Ekip aynı dosya baytlarını kullanır. Drive büyük veri, çalışma görüntüleri, ağırlık ve koşu artefaktları içindir. GitHub kod, konfigürasyon, küçük sentetik fixture, teknik belge ve paylaşılabilir küçük sonuç özetleri içindir. Koşular checkpoint ile birlikte [run dizini](../docs/contracts.md) olarak paylaşılır.
