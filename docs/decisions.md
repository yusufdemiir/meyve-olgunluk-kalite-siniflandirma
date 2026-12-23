# Teknik karar kaydı

`VERIFIED` veri analizinin veya doğrulamanın kayıtlı bulgularını gösterir. `APPROVED` ekipçe kabul edilen kararları, `PROPOSED` ekip onayına sunulan diğer araştırma ve entegrasyon kararlarını, `PENDING_VALIDATION` ise saha, pilot veya ortam doğrulaması bekleyen maddeleri gösterir.

## APPROVED — K1 veri sürümü ve split dondurma

Ekip adına proje sorumlusu K1, K2, K3 ve K4'ün veri sürümünü onayladığını bildirdi. `k1-candidate-v1` nihai deneylerde kullanılacak dondurulmuş veri sürümüdür. Kaynak sürüm adı, mevcut K2 koşularıyla izlenebilirliği korumak için aynen kullanılır.

Yetkili kaynak [k1-veri-v1 release'inin K1_paylasim.zip teslimi](https://github.com/yusufdemiir/meyve-olgunluk-kalite-siniflandirma/releases/tag/k1-veri-v1). Çalışma veri kökü `K1_paylasim/data/kullanilacak_veriler/` ve kaynak liste `K1_paylasim/k1_teslim_adayi/manifest.csv` dosyasıdır.

| Manifest | Kayıt | SHA-256 |
|---|---:|---|
| Kaynak `manifest.csv` | 3087 | `89b290723302f399a85b1b3e09a693ddda4c7d2915eb2e8b4f47d9c55e221783` |
| `splits/ripeness.csv` | 1960 | `6cd8fa2902deae45d290b1e629f29491fd8ecaa57fc7dde327f0829794e23d18` |
| `splits/quality.csv` | 1127 | `a83966a1c110e07032b02fefc5f1a2b1e62a5c5a3e6ff397ed02a753b7788b16` |

| Görev | Train | Validation | Test |
|---|---:|---:|---:|
| Olgunluk | 1376 | 292 | 292 |
| Kalite | 789 | 169 | 169 |

Çelişkili etiket taşıyan 38 birebir tekrar çiftindeki 76 görüntü dışarıda kalır. Olgunlukta 162, kalitede 1011 koruyucu grup kullanılır. K1 teslimindeki kaynak manifest arşivden tekrar okunarak hash'i doğrulandı. İki görev manifesti [mevcut dönüştürücü](../src/data/k1/export_manifests.py) ile üretildi ve ortak şema denetiminden geçti. Türetilen CSV'lerde yalnızca grup kimliklerine görev ön eki eklenir. Örnek kimlikleri, görüntü yolları, etiketler, grup üyeliği ve split atamaları korunur.

Kabul edilen veri sınırlılıkları:

- Tarih damgası, fon ve yüzey işareti temizliği uygulanmamıştır. Tarih gözlenen 208 fotoğraf bir alt sınırdır.
- Olgunlukta 1177 yakın çift manuel incelenmemiştir. Koruyucu gruplar kesin fiziksel meyve kimliği değildir. Algısal sızıntı riski raporda yer alır.
- Kalitede `Class_A/image_276.jpg` ile `Class_B/image_152.jpg` yakın çiftinin kaynak etiketleri korunmuştur. Katalog ile arşivdeki toplam 1738/1748 farkının nedeni açıklığa kavuşmamıştır.
- Kalite etiketleri görüntü düzeyindedir. İç kalite, sertlik veya gıda güvenliği ölçümü iddia edilmez.

K2 mevcut koşularında kaynak birleşik manifesti kullanır. K3 ve K4 ortak arayüz için yukarıdaki görev CSV'lerini kullanır. Tüm yöntemler aynı örnekleri ve split'leri tüketir. CSV'lerin hash'leri deney başlamadan doğrulanır. Split değişikliği, dışlanan örneklerin geri alınması veya ortak çalışma görüntülerinin değiştirilmesi yeni veri sürümü ve ekip onayı gerektirir.

K1 veri kabulü tamamlanmıştır. Bu karar K2'nin nihai test çıktılarının doğrulandığı, K3 pilot parametrelerinin veya K4 XAI protokolünün tamamlandığı anlamına gelmez. Her rolün kalan deney çalışmaları görev planına göre ilerler.

## Görev tanımında sabit hükümler

- Muzla sınırlı iki bağımsız görev, ayrı modeller ve sınıf eşlemeleri. Düzeltme sonrasında [veri envanterindeki](../data/README.md) Drive kök ID'si geçerlidir.
- Koruyucu gruplama ve dışlama politikalarının sınırları, seed 42 ile görev bazlı %70/%15/%15 split, split dondurma ve test izolasyonu. [Veri protokolü](data-collection-protocol.md)
- HSV/LBP + SVM, CLIP ViT-B/32 zero-shot ve ImageNet ön eğitimli EfficientNet-B0 araştırma planına dahildir. EfficientNet referansı 224 px, ablasyon yalnız kalite için 128/224/384 px, eğitim seed'leri 42/123/3407 ve 12 nihai derin öğrenme koşusu planlanmıştır. Ana seçim metriği validation macro F1 ve eğitim sınırı dört saattir. Akademik gereksinimler [proje gereksinimlerinde](project-requirements.md) yer alır. [Deney protokolü](experiment_protocol.md)

## VERIFIED

| Bulgu | Önceki analiz |
|---|---|
| Arşiv bütünlüğü ve veri envanteri | İki arşivin MD5'i önceki Colab çalışmasında doğrulandı. Olgunlukta 1960, kalitede 1203 muz ve ayrı 545 guava sayıldı. Çözünürlükler, sınıf dağılımları ve kapsam [veri envanterinde](../data/README.md) kayıtlıdır. |
| Olgunluk tekrar/grup analizi | Bozuk görüntü ve birebir tekrar bulunmadı. 490 dört açılı aday, 165 çeşit-numara adayı, bunların içinde dört evre boyunca ortak numaralı 85 aday görüldü. Çeşit-numara + pHash 0 kuralı 163 aday grup ve en büyük 28 görüntülük grup üretti. Toplu pHash ≤6 birleştirmesi 1784 görüntüyü tek gruba bağladı. |
| Kalite tekrar/grup analizi | Bozuk görüntü bulunmadı. Farklı sınıflı 38 birebir çift saptandı. Dışlama sonrası öngörü 1127 kalite görüntüsü. pHash ≤6 incelemesinde 1011 grup, en büyük grupta 9 görüntü görüldü. Şüpheli farklı etiketli çift [veri protokolünde](data-collection-protocol.md) kayıtlıdır. |

## PROPOSED

| Karar | Ekip görüşü gereken ayrıntı |
|---|---|
| Sürümlü entegrasyon sözleşmeleri | Dondurulmuş K1 manifestleri yukarıda onaylandı. Diğer sözleşme önerileri arasında lineage/exclusion şemaları, tahmin toleransı ve karar kuralı, checkpoint metadata ve koşu JSON biçimi yer alır. [Teknik sözleşmeler](contracts.md) |
| Karşılaştırma ve sızıntı denetimi | SVM olasılık üretiminin hangi gruplu train protokolüyle yapılacağı, örneklem standart sapması, QWK yorum sınırı, sıfır payda ve checkpoint eşitlik kuralları. [Deney protokolü](experiment_protocol.md) |
| Birleştirme iş akışı | Ortak Python modüllerinin dosya yolları ve tekil sahipleri, değişiklik onayı, artefakt paylaşım konumu. [Görev dağılımı](task_assignments.md) |

## PENDING_VALIDATION

| Sorumlu | Doğrulanacak konu |
|---|---|
| K3 | Dondurulan çalışma görüntülerinde en-boy oranı koruyan kare girdi, padding ve model ön işleme ayrıntılarının pilotla doğrulanması. |
| K2 | [Seçilen SVM ve CLIP validation koşuları](reports/k2_experiment_protocol.md) mevcut. Nihai test çıktılarının teslimi ve doğrulaması açık. Test verisi seçim için kullanılmaz. |
| K3 | Validation pilotlarıyla öğrenme oranı, batch size, optimizer, epoch, early stopping, katman dondurma ve koşunun dört saat içinde tamamlanabilirliği. |
| K4 | Leke anotasyonu örneklem büyüklüğü, örnek seçim kuralı, maskeleme ve güven değişimi ölçümü. |
| K3 | Gerçek geliştirme sırasında Colab/CUDA ortamını, PyTorch/Torchvision uyumunu ve güvenli checkpoint yüklemeyi doğrular. Colab henüz doğrulanmadı. |
| Her geliştirici | Kendi görevine özgü bağımlılıklarını kullanacağı ortamda doğrular. |

## Phase 03 entegrasyon notları

- **PROPOSED** — Phase 04, önceki yerleşim önerilerini `results/{task}/{model_name}/{run_id}/` ve aynı run içindeki `checkpoint/` ile birleştirdi. JSON v2 yolları run dizinine göre yorumlanır. Kod ve sentetik testler bu standardı uygular. Ekip onayı bekleniyor. [Artefakt yerleşimi](contracts.md)
- **APPROVED** — K1 veri dondurma teslimi tamamlandı. Roadmap'teki sonraki aşamalar [teslim bağımlılıklarında](task_assignments.md) tanımlıdır.
- **PENDING_VALIDATION** — YAML planlarındaki veri sürümü `k1-candidate-v1` olarak belirlenmiştir. Pilot parametreleri `null` durumundadır ve gerçek eğitimden önce çözülmelidir. İki platformda aynı dondurulmuş manifest hash'ini ve seçilecek güvenli checkpoint yükleyicisini doğrulayın.
- **PROPOSED** — Windows CPU ve Colab GPU için kurulum/constraints kayıtlarını ayrı tutun. K2, CLIP/LBP bağımlılıklarını kendi ortamında doğrular. [Ortam doğrulaması](foundation-validation.md)
- Ortak OpenCV sağlayıcısı `opencv-python-headless`. [Ortam doğrulaması](foundation-validation.md)
