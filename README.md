# P24 — Meyve Olgunluk ve Kalite Sınıflandırması

Proje, muz görüntülerinde iki bağımsız ince taneli sınıflandırma görevi yürütür. `ripeness` olgunluğu, `quality` veri setindeki görüntü düzeyinde kalite etiketini tahmin eder. Her görev kendi veri seti, sınıf eşlemesi, modeli ve değerlendirmesiyle yürütülür. Geliştirme süresi hazırlıktan sonra 10 gündür.

Depoda ortak Python doğrulayıcıları, K1 veri hazırlama ve yükleme kodu, K2 HSV/LBP + SVM ve CLIP zero-shot baseline kodu ve K3 EfficientNet-B0 eğitim ve test kodu bulunur. K3'ün 12 nihai model koşusu tamamlandı. K4, ortak değerlendirme ve açıklanabilirlik aşamasına geçebilir.

| Belge | İçerik |
|---|---|
| [AGENTS.md](AGENTS.md) | Codex ve geliştiriciler için çalışma kuralları |
| [Proje gereksinimleri](docs/project-requirements.md) | Kapsam, kabul ölçütleri ve akademik teslim |
| [Veri envanteri](data/README.md) | Kaynaklar, lisanslar, Drive erişimi ve önceki EDA |
| [Veri hazırlama protokolü](docs/data-collection-protocol.md) | Bütünlük, temizleme, gruplama ve split |
| [K1–K2 teslim ve kullanım rehberi](docs/reports/k1_k2_handoff.md) | Release dosyaları, görev manifestleri ve baseline durumları |
| [K3 nihai test ve K4 teslimi](docs/reports/k3_final_test_and_k4_handoff.md) | 12 model, test sonuçları, referans checkpoint'leri ve model yükleme |
| [Onaylı test ve XAI protokolü](docs/reports/k3_test_protocol.json) | Dondurulan metrikler, Grad-CAM ve leke maskeleme kuralları |
| [Etiketleme rehberi](docs/labeling-guide.md) | Merkezi sınıf indeksleri ve şüpheli etiketler |
| [Teknik sözleşmeler](docs/contracts.md) | Manifest, Dataset, tahmin, checkpoint ve deney kayıtları |
| [Deney protokolü](docs/experiment_protocol.md) | Modeller, koşu matrisi, metrikler ve XAI |
| [Karar kaydı](docs/decisions.md) | Doğrulanmış bulgular, öneriler ve açık doğrulamalar |
| [Görev dağılımı](docs/task_assignments.md) | K1–K4 sahipliği ve teslim sırası |
| [Ortam ve Colab doğrulaması](docs/foundation-validation.md) | Temiz Windows ortamı, güvenli snapshot ve Colab raporu |

## Ortak altyapıyı doğrulama

Mevcut geliştirme ortamında repository kökünden `python -m pytest -q -rs` ve `python -m ruff check .` çalıştırın. Testler geçici dizinlerde sentetik PNG ve CSV dosyaları üretir. Gerçek veri veya eğitim gerektirmez. PyYAML ya da PyTorch bulunmadığında ilgili testlerin atlanma nedeni pytest çıktısında açıklanır.

K1 veri sürümü `k1-candidate-v1` ekipçe kabul edildi. [Dondurulan manifestlerin hash'leri ve kabul edilen sınırlılıklar](docs/decisions.md#approved--k1-veri-s%C3%BCr%C3%BCm%C3%BC-ve-split-dondurma) kayıtlıdır. K3'ün validation pilotlarından seçilen ayarlar `configs/` altında, nihai koşuların dondurma kaydı [test freeze dosyasında](docs/reports/k3_test_freeze.json) yer alır. Veri kökü seçimi ve metadata kuralları [teknik sözleşmelerde](docs/contracts.md) tanımlıdır.

## K4 başlangıcı

1. [K1 veri release'inden](https://github.com/yusufdemiir/meyve-olgunluk-kalite-siniflandirma/releases/tag/k1-veri-v1) dondurulmuş görüntüleri edinin ve manifest hash'lerini doğrulayın.
2. [K3 nihai test release'inden](https://github.com/yusufdemiir/meyve-olgunluk-kalite-siniflandirma/releases/tag/k3-test-v1) teslim ZIP'inin tüm parçalarını ve SHA-256 dosyalarını indirin. [Arşivi birleştirme yönergesini](docs/reports/k3_final_test_and_k4_handoff.md#6-k4-teslim-içeriği-ve-doğrulama) izleyip doğrulanan ZIP'i `results/` altına açın. Her koşunun checkpoint'i, metadata'sı ve tahminleri `results/{task}/efficientnet_b0/{run_id}/` altında bulunur.
3. [K3 teslim raporunu](docs/reports/k3_final_test_and_k4_handoff.md) ve [onaylı protokolü](docs/reports/k3_test_protocol.json) okuyun. Önceden seçilmiş 70 örnekte maske anotasyonlarını tahminlere bakmadan hazırlayın.
4. [K2 baseline release'ini](https://github.com/yusufdemiir/meyve-olgunluk-kalite-siniflandirma/releases/tag/k2-model-v1) ve [K2 seçim protokolünü](docs/reports/k2_experiment_protocol.md) kontrol edin. Nihai K2 test tahminlerinin teslimini K2 sorumlusu ile doğrulayın; tüm modellerin ortak karşılaştırması bu girdilere bağlıdır.
