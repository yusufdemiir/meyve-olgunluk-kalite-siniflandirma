# Ekip görev dağılımı

Kişi isimleri henüz atanmadı. Aşağıdaki kodlar sahiplik sınırlarını tanımlar. Her üye kendi teknik raporunu, testlerini ve IEEE bildirisine görevine ilişkin katkısını hazırlar.

| Rol ve branch | Sorumluluk ve teslim |
|---|---|
| K1 — `feature/data-pipeline` | Veri erişimi ve ham bütünlük doğrulaması, temizleme, tekrar ve sızıntı denetimi, koruyucu gruplama, manifest ve split, Dataset/DataLoader, ortak görüntü dönüşümleri, veri raporu ve testleri. Dondurulmuş manifestleri, sürüm ve hash'leri diğer üyelere teslim eder. |
| K2 — `feature/baseline-models` | HSV/LBP özellikleri, SVM ve CLIP zero-shot. Her iki görevin baseline deneyleri, standart tahmin dosyaları, baseline raporu ve testleri. |
| K3 — `feature/deep-learning` | EfficientNet-B0, eğitim ve doğrulama döngüleri, checkpoint sistemi, pilotlar, referans eğitimleri, kalite çözünürlük ablasyonu, eğitim sonuçları ve model testleri. K4'e yeniden yüklenebilir checkpoint ve metadata sağlar. |
| K4 — `feature/explainability` | Ortak değerlendirme, Grad-CAM, leke maskeleme, hata analizi, model karşılaştırmaları, entegrasyon testleri ve nihai sonuçların birleştirilmesi. K2/K3 tahmin CSV'lerini aynı değerlendirme kurallarıyla tüketir. |

K1'in dondurulmuş manifesti K2, K3 ve K4 için ortak girdidir. K1 kabulü tamamlanmadan nihai eğitim başlamaz. Sözleşmelerin paylaşılması, ekip üyelerinin kendi alanlarında geliştirmeye başlamasını sağlar. Değerlendirme ve XAI teslimleri sürümlü veri, sonuç ve model artefaktlarına dayanır.

Başka bir role ait modüllerde değişiklik için ilgili sahipten izin alın. Ortak sözleşme değişikliği önerisinde etkilenen üretici ve tüketicileri, şema sürümünü ve geçiş planını belirtin. Uygulama öncesinde ekip onayı alın.

## Phase 03 dosya sahipliği

| Sahip | Dosyalar |
|---|---|
| Entegrasyon sorumlusu | `src/common/`, `configs/`, `AGENTS.md`, ortak sözleşmeler, bağımlılık dosyaları, ortak test fixture'ları ve `tests/integration/` |
| K1 | `src/data/`, veri hazırlama testleri ve veri raporları |
| K2 | `src/baselines/`, baseline testleri ve baseline raporları |
| K3 | `src/models/`, `src/training/`, model ve eğitim testleri, eğitim raporları |
| K4 | `src/evaluation/`, `src/explainability/`, değerlendirme ve XAI testleri, sonuç raporları |

K4 entegrasyon testlerine katkı verir. Ortak dosya değişiklikleri entegrasyon sorumlusunun incelemesinden geçer. Teknik raporların yeri [docs/reports](reports/README.md).

Her geliştirici kendi görevine özgü bağımlılıkları çalışma ortamında doğrular. K3 Colab/CUDA ortamını [kalite pilotunda](reports/k3_first_quality_pilot.md) doğruladı ve 12 nihai modelin [test ve K4 teslimini](reports/k3_final_test_and_k4_handoff.md) tamamladı.

## Teslim bağımlılıkları

1. K2, K3 ve K4 sentetik fixture'larla K1'i beklemeden modül geliştirebilir.
2. Gerçek deneyler K1'in doğruladığı ve dondurduğu görev manifestlerini bekler. Önerilen teslim Gün 2 saat 18.00. Nihai eğitimler bu teslimden sonra başlar.
3. K3 doğrulanmış veriyle train/validation pilotundan çıkan checkpoint'i, metadata ve preprocessing bilgileriyle K4'e erken teslim eder. K4 test verisine bakmadan pilot checkpoint ile XAI altyapısını geliştirir.
4. Model, checkpoint seçimi ve deney parametreleri dondurulduktan sonra nihai test değerlendirmesi yapılır. Test sonuçlarıyla model seçimi tekrar açılmaz.
5. Takvim ortak altyapı ekipçe onaylandıktan sonra başlar. Aşağıdaki saatler önerilen teslim hedefleridir. Kesin tarihler ekip onayıyla belirlenir.

| Gün ve saat | Teslim |
|---|---|
| Gün 1, 21.00 | Tüm ekipten ilk kodlar ve sentetik testler |
| Gün 2, 18.00 | K1 doğrulanmış ve dondurulmuş veri ve manifest |
| Gün 3, 21.00 | K3 pilot checkpoint |
| Gün 5, 18.00 | K2 baseline |
| Gün 5, 21.00 | K3 referans checkpoint |
| Gün 7, 16.00 | K3 ablasyon sonuçları |
| Gün 7, 23.00 | K4 değerlendirme ve XAI sonuçları |
| Gün 8, 21.00 | Entegrasyon ve Code Freeze |
| Gün 9, 21.00 | IEEE bildiri taslağı |
| Gün 10, 18.00 | Nihai teslim |
