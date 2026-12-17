# Teknik karar kaydı

`VERIFIED` önceki veri analizinin bildirilen bulgularını gösterir. Bu aşamada arşivler tekrar açılmadı. `PROPOSED` ekip onayına sunulan araştırma veya entegrasyon kararlarını gösterir. `PENDING_VALIDATION` saha, pilot veya ortam doğrulaması bekleyen maddelerdir. Görev tanımında sabit olan hükümler aşağıda ayrı gösterilir. Ekip onayı kaydedilmiş değildir.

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
| Sürümlü entegrasyon sözleşmeleri | Görev bazlı manifest, deterministik kimlik üretimi, kanonik CSV ve manifest hash'i, lineage/exclusion şemaları, tahmin toleransı ve karar kuralı, checkpoint metadata ve koşu JSON biçimi. [Teknik sözleşmeler](contracts.md) |
| Karşılaştırma ve sızıntı denetimi | SVM olasılık üretiminin hangi gruplu train protokolüyle yapılacağı, örneklem standart sapması, QWK yorum sınırı, sıfır payda ve checkpoint eşitlik kuralları. [Deney protokolü](experiment_protocol.md) |
| Birleştirme iş akışı | Ortak Python modüllerinin dosya yolları ve tekil sahipleri, değişiklik onayı, artefakt paylaşım konumu. [Görev dağılımı](task_assignments.md) |

## PENDING_VALIDATION

| Sorumlu | Doğrulanacak konu |
|---|---|
| K1 | Arşiv ve muz sayımları, katalogdaki 1738 ile önceki 1748 toplam arasındaki fark, 38 çift ve 76 dışlama, kalite yakın benzer çifti, pHash parametreleri ve gerçek bileşen sayıları, grup bazlı bölme algoritması, veri sızıntısı ve nihai split dağılımı. 3087 aday görüntü ön beklentidir. |
| K1 ve K3 | Tarih damgası temizleme kararı, ortak görüntü işleme ve kare girdide en-boy oranı koruma yöntemi. |
| K2 | SVM olasılık yönteminin pilotu, CLIP prompt ve skor üretim seçimi. Test verisi seçim için kullanılmaz. |
| K3 | Validation pilotlarıyla öğrenme oranı, batch size, optimizer, epoch, early stopping, katman dondurma ve koşunun dört saat içinde tamamlanabilirliği. |
| K4 | Leke anotasyonu örneklem büyüklüğü, örnek seçim kuralı, maskeleme ve güven değişimi ölçümü. |
| K3 | Gerçek geliştirme sırasında Colab/CUDA ortamını, PyTorch/Torchvision uyumunu ve güvenli checkpoint yüklemeyi doğrular. Colab henüz doğrulanmadı. |
| Her geliştirici | Kendi görevine özgü bağımlılıklarını kullanacağı ortamda doğrular. |

## Phase 03 entegrasyon notları

- **PROPOSED** — Phase 04, önceki yerleşim önerilerini `results/{task}/{model_name}/{run_id}/` ve aynı run içindeki `checkpoint/` ile birleştirdi. JSON v2 yolları run dizinine göre yorumlanır. Kod ve sentetik testler bu standardı uygular. Ekip onayı bekleniyor. [Artefakt yerleşimi](contracts.md)
- **PROPOSED** — K1 veri dondurma teslimi Gün 2 saat 18.00. Nihai deneyler teslimden sonra başlar. Gün 10 proje teslimidir. Mevcut Phase 02 belgelerinde bu sıralamayla çelişen gün veya saat yok. [Teslim bağımlılıkları](task_assignments.md)
- **PENDING_VALIDATION** — Hazır YAML planlarındaki veri sürümü ve pilot parametreleri `null`. Ortak doğrulama gerçek eğitimden önce bu alanların doldurulmasını gerektirir. İki platformda aynı dondurulmuş manifest hash'ini ve seçilecek güvenli checkpoint yükleyicisini doğrulayın.
- **PROPOSED** — Windows CPU ve Colab GPU için kurulum/constraints kayıtlarını ayrı tutun. K2, CLIP/LBP bağımlılıklarını kendi ortamında doğrular. [Ortam doğrulaması](foundation-validation.md)
- Ortak OpenCV sağlayıcısı `opencv-python-headless`. [Ortam doğrulaması](foundation-validation.md)
