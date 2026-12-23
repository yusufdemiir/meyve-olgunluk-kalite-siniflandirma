# K3 kalite parametre seçimi ve olgunluk pilotu

## Deney düzeni

K1'in ekipçe onaylanan `k1-candidate-v1` veri sürümü kullanıldı. Kalite ve olgunluk modelleri kendi ayrı manifestleri ve merkezi sınıf sıralarıyla eğitildi. Paket, manifest ve kullanılan train/validation dosyalarının SHA-256 özetleri doğrulandı. Pilot sırasında test görüntüleri çıkarılmadı ve test tahmini üretilmedi.

| Görev | Train | Validation | Manifest SHA-256 |
|---|---:|---:|---|
| Kalite | 789 | 169 | `a83966a1c110e07032b02fefc5f1a2b1e62a5c5a3e6ff397ed02a753b7788b16` |
| Olgunluk | 1376 | 292 | `6cd8fa2902deae45d290b1e629f29491fd8ecaa57fc7dde327f0829794e23d18` |

Koşular aynı Mac GPU ortamında (MPS, arm64), Python 3.13.2, PyTorch 2.14.1 ve TorchVision 0.29.1 ile sırasıyla yapıldı. Önceki [ilk kalite pilotu ve Colab/CUDA doğrulaması](k3_first_quality_pilot.md) bu aşama için temel oluşturdu. Tüm yeni pilotlar seed 42 ile karşılaştırıldı. Nihai protokolün diğer seed'leri ve çözünürlük koşuları bu aşamaya dahil değildir.

## 1. Kalite için kontrollü parametre karşılaştırması

İlk pilot iki epoch ile eğitim zincirinin çalıştığını gösterdi. Kaliteyi geliştirmek için üç koşuda 224 px, batch 16, ImageNet ön ağırlıkları, AdamW ve ağırlık çürümesi 0,0001, yalnız train için %50 yatay çevirme, cross entropy, altı epoch üst sınırı ve Macro F1 erken durdurma sabrı 3 sabit tutuldu. Bir koşuda iki öğrenme oranı birlikte aynı katsayıyla düşürüldü. Diğerinde eğitilebilir son özellik bloğu sayısı birden ikiye çıkarıldı.

| Profil | Sınıflandırıcı / özellik LR | Eğitilebilir son özellik bloğu | Eğitilebilir parametre | En iyi epoch | Validation Macro F1 | Accuracy | En iyi val loss | Süre (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Referans (`reference`) | 0,001 / 0,0001 | 1 | 416.003 | 6 | %98,69 | %98,82 | 0,0812 | 84,09 |
| Düşük LR (`lower_lr`) | 0,0003 / 0,00003 | 1 | 416.003 | 5 | %90,07 | %91,72 | 0,2668 | 80,85 |
| İki son blok (`deeper`) | 0,001 / 0,0001 | 2 | 1.133.235 | 6 | %98,69 | %98,82 | 0,0376 | 84,25 |

Bu üç run aynı eğitim kodu commit'i `855693193a6853fa43cf39fdc3ccd81de1a824d6` ile tamamlandı.

| Profil | Run ID |
|---|---|
| Referans | `543d37fb441a4993923d4e539ed930d2` |
| Düşük LR | `90346fb853144275b59b455bc88524a2` |
| İki son blok | `d39a264159fe4d28b22c8facebaad1a9` |

En yüksek Macro F1 referans ve iki son blok koşularında tam olarak eşitti (0,9868867814). Her ikisi de 169 görüntünün 167'sini doğru tahmin etti ve aynı confusion matrix'i üretti. İki blok koşusunun validation loss'u daha düşüktü. Ana seçim ölçütü Macro F1 olduğundan eşitlikte daha az eğitilebilir parametre ve daha az dondurma değişikliği gerektiren referans profili seçildi. Düşük LR aynı eğitim bütçesinde daha yavaş öğrendi. Batch 16 ve AdamW gibi sabit tutulan ayarlar bu koşulda başarılı biçimde doğrulandı; her biri için ayrı arama yapılmadı.

## 2. Kalite epoch sınırı ve erken durdurma

Seçilen referans profilinde en iyi checkpoint altıncı epoch'ta bulunduğu için aynı seed ve konfigürasyonla yeniden eğitim başlatıldı. Yalnız epoch üst sınırı 6'dan 10'a yükseltildi. İlk altı epoch'un ölçümleri önceki koşuyla aynıydı.

| Epoch | Train loss | Val loss | Validation Macro F1 | Validation accuracy |
|---:|---:|---:|---:|---:|
| 1 | 0,5784 | 0,3266 | %83,37 | %86,98 |
| 2 | 0,2772 | 0,2282 | %89,10 | %91,12 |
| 3 | 0,2113 | 0,1770 | %94,49 | %95,27 |
| 4 | 0,1472 | 0,1342 | %94,49 | %95,27 |
| 5 | 0,1069 | 0,1114 | %97,41 | %97,63 |
| **6** | **0,0975** | **0,0812** | **%98,69** | **%98,82** |
| 7 | 0,0664 | 0,0877 | %95,95 | %96,45 |
| 8 | 0,0456 | 0,0841 | %97,35 | %97,63 |
| 9 | 0,0478 | 0,0694 | %98,02 | %98,22 |

Üç ardışık epoch boyunca en iyi Macro F1 aşılamayınca koşu dokuzuncu epoch'ta erken durduruldu. Altıncı epoch'taki ağırlıklar yeniden yüklenerek validation tahminleri doğrulandı. Train loss düşmeye devam ederken seçilen validation metriğinin iyileşmemesi, eğitimdeki hatanın tek başına model seçiminde yeterli olmadığını gösterir.

| Alan | Değer |
|---|---|
| Run ID | `3a6c9ee80dcd4d7897b956375dd4e9cd` |
| Git commit | `7a4c58932bc412affa238c7ab74ad8f3addce8be` |
| Süre | 125,65 saniye |
| En iyi epoch | 6 |
| Gerçekleşen epoch | 9 |
| Durum | `completed`, checkpoint yeniden yükleme doğrulandı |

Seçilen kalite modelinin validation confusion matrix'i:

| Gerçek / Tahmin | Class_A | Class_B | Defect |
|---|---:|---:|---:|
| Class_A | 72 | 2 | 0 |
| Class_B | 0 | 38 | 0 |
| Defect | 0 | 0 | 57 |

İlk iki epoch'luk Mac pilotunda 26/38 doğru Class_B tahmini varken seçilen model 38/38 doğru Class_B tahmini yaptı. İki Class_A örneği Class_B olarak tahmin edildi. Bu değerler validation ölçümüdür.

## 3. K3 kalite referansı için seçilen eğitim parametreleri

| Parametre | Seçilen değer | Gerekçe |
|---|---|---|
| Mimari | ImageNet ön eğitimli EfficientNet-B0, 3 çıkış | Ortak deney protokolü |
| Giriş | 224 × 224, gri letterbox, RGB, ImageNet normalizasyonu | Referans çözünürlük, geometriyi koruma |
| Öğrenme oranı | Sınıflandırıcı 0,001, son özellik bloğu 0,0001 | Karşılaştırılan düşük LR'den daha yüksek validation Macro F1 |
| Katman dondurma | Son 1 özellik bloğu ve sınıflandırıcı eğitilir | İki bloğa göre aynı en iyi Macro F1, az sayıda eğitilebilir parametre |
| Batch size | 16 | Pilotlarda bellek ve eğitim akışı doğrulandı |
| Optimizasyon | AdamW, weight decay 0,0001, sabit LR | Pilotlarda kullanılan başarılı ayar |
| Loss | Cross entropy, ağırlıksız | Aynı sınıf eşlemesi ve pilot sırasında doğrulanan eğitim |
| Epoch üst sınırı | 10 | Uzatılmış koşuyla ölçüldü |
| Early stopping | Validation Macro F1, patience 3, iyileşme için kesin artış | Üç iyileşmeyen epoch sonrasında gözlenen durdurma |
| Augmentation | Sadece train'de yatay çevirme olasılığı 0,5 | Renk ve görünümü korur; pilot boyunca aynı kaldı |
| Checkpoint kuralı | En yüksek validation Macro F1, eşitlikte en erken epoch | Ortak seçim metriği |
| Eğitim seed'leri | Pilot 42; nihai deney planı 42, 123, 3407 | K1 split bağımsız olarak sabit |

Bu değerler K3'ün kalite referansı için validation tabanlı önerilen ayarlarıdır. Ortak `configs/quality.yaml` ve `configs/ablation.yaml` planlarına nihai deney öncesinde entegrasyon incelemesiyle aktarılmalıdır. Üç nihai seed ve kalite çözünürlük koşulları ayrıca yürütülecektir.

Referans kalite pilotunu tekrar üretme komutu (repo kökünden):

```bash
python -m src.training.pilot --task quality --profile reference --epochs 10 \
  --device cuda --data-root /path/to/quality-data
```

Mac'te `--device mps` kullanılabilir. Her çalıştırma benzersiz run dizini oluşturur.

## 4. Olgunluk pilotu

Kalite için seçilen referans öğrenme oranları, katman dondurma politikası ve preprocessing, olgunluk için başlangıç ayarı olarak kullanıldı. Olgunluk modelinde ImageNet ön ağırlıklarından başlayan bağımsız EfficientNet-B0 ve dört sınıflı yeni sınıflandırıcı eğitildi. Pilot epoch üst sınırı 6 tutuldu. Olgunluk parametreleri için ayrı seçim deneyleri bu aşamada gerçekleştirilmedi.

| Sınıf | Train | Validation |
|---|---:|---:|
| Unripe | 288 | 60 |
| Half_Ripe | 344 | 72 |
| Ripe | 432 | 92 |
| Overripe | 312 | 68 |
| **Toplam** | **1376** | **292** |

| Epoch | Train loss | Val loss | Validation Macro F1 | Validation accuracy |
|---:|---:|---:|---:|---:|
| 1 | 0,8246 | 0,7080 | %73,55 | %73,97 |
| 2 | 0,5713 | 0,7204 | %74,50 | %75,68 |
| 3 | 0,4873 | 0,6837 | %75,84 | %77,05 |
| 4 | 0,4244 | 0,7796 | %77,40 | %77,74 |
| **5** | **0,3546** | **0,7280** | **%78,32** | **%78,42** |
| 6 | 0,3508 | 0,7719 | %77,14 | %77,74 |

Beşinci epoch'un checkpoint'i seçildi. Sonraki epoch'ta eğitim loss'u azalmaya devam ederken validation Macro F1 düştü. Bu nedenle son epoch yerine en iyi validation checkpoint'i kullanıldı.

| Gerçek / Tahmin | Unripe | Half_Ripe | Ripe | Overripe |
|---|---:|---:|---:|---:|
| Unripe | 58 | 2 | 0 | 0 |
| Half_Ripe | 12 | 42 | 6 | 12 |
| Ripe | 0 | 9 | 64 | 19 |
| Overripe | 0 | 0 | 3 | 65 |

292 validation görüntüsünün 229'u doğru sınıflandırıldı. Unripe için recall %96,67, Half_Ripe için %58,33, Ripe için %69,57 ve Overripe için %95,59 ölçüldü. En çok hata Half_Ripe ve Ripe sınıflarında gözlendi. Ripe görüntülerinin 19'u Overripe olarak tahmin edildi. Bu sonuçlar olgunluk sınıflandırmasının ara evrelerindeki ayrım zorluğunu validation üzerinde gösterir. Gelecek olgunluk pilotlarında özellik katmanı ince ayarı ve epoch bütçesi değerlendirilebilir.

| Alan | Değer |
|---|---|
| Run ID | `4dc342a277d9418a911d83672c78632f` |
| Git commit | `7a4c58932bc412affa238c7ab74ad8f3addce8be` |
| Süre | 90,77 saniye |
| En iyi epoch | 5 |
| Durum | `completed`, checkpoint yeniden yükleme doğrulandı |

Olgunluk pilotunu tekrar üretmek için:

```bash
python -m src.training.prepare_pilot_data --task ripeness \
  --archive /path/to/K1_paylasim.zip --data-root /path/to/ripeness-data
python -m src.training.pilot --task ripeness --profile reference --epochs 6 \
  --device cuda --data-root /path/to/ripeness-data
```

## 5. Doğrulama ve teslim

Sentetik testler her iki görevde train/validation ve checkpoint zincirini test görüntüleri diskten kaldırılmış durumda çalıştırdı. Ayrıca iki bloklu dondurma politikası ve epoch sınırı değişikliği sınandı. Beş gerçek yeni koşunun tamamında validation tahminleri ve güvenli checkpoint yeniden yükleme doğrulaması başarılı oldu. Test tahminleri üretilmedi.

K3'e özgü sentetik ve politika testlerinin beşi de geçti. Ortak altyapı ve K3 dahil 146 test geçti; önceki yerel ortamda `scikit-image` eksikliği belgelenen üç K2 test modülü bu çalıştırmada dışarıda bırakıldı. Beş gerçek run için yeniden yapılan artefakt doğrulaması ve manifestle validation tahminlerinin birebir eşleştirilmesi de başarılı oldu.

Seçilen kalite ve olgunluk pilotlarının teslim dizinleri:

- `results/quality/efficientnet_b0_pilot/3a6c9ee80dcd4d7897b956375dd4e9cd/`
- `results/ripeness/efficientnet_b0_pilot/4dc342a277d9418a911d83672c78632f/`

Her dizinde run kimliği, konfigürasyon, eğitim geçmişi, validation tahmin CSV'si, metrikler ve SHA-256 doğrulanmış checkpoint bulunur. Bu pilot checkpoint'ler K4'ün validation görüntüleriyle Grad-CAM ve hata analizi altyapısını geliştirmesinde kullanılabilir. Nihai test değerlendirmesi, referans ve ablasyon eğitimleri için konfigürasyon dondurması sonraki aşamadır.

Yerel teslim için `k3-quality-pilot-3a6c9ee8.zip` ve `k3-ripeness-pilot-4dc342a2.zip` oluşturuldu ve ZIP bütünlüğü doğrulandı. Model ağırlıkları Git'e dahil edilmedi.
