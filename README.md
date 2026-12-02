# P24 — Meyve Olgunluk ve Kalite Sınıflandırması

Proje, muz görüntülerinde iki bağımsız ince taneli sınıflandırma görevi yürütür. `ripeness` olgunluğu, `quality` veri setindeki görüntü düzeyinde kalite etiketini tahmin eder. Her görev kendi veri seti, sınıf eşlemesi, modeli ve değerlendirmesiyle yürütülür. Geliştirme süresi hazırlıktan sonra 10 gündür.

Repository ortak Python doğrulayıcıları, görev konfigürasyonları ve sentetik sözleşme testleri içerir. Veri hazırlama ve eğitim kodları sonraki aşamalarda geliştirilecektir. Python ve bağımlılık sürümleri Windows ve Google Colab ortamlarında doğrulama yapıldıktan sonra sabitlenecektir.

| Belge | İçerik |
|---|---|
| [AGENTS.md](AGENTS.md) | Codex ve geliştiriciler için çalışma kuralları |
| [Proje gereksinimleri](docs/project-requirements.md) | Kapsam, kabul ölçütleri ve akademik teslim |
| [Veri envanteri](data/README.md) | Kaynaklar, lisanslar, Drive erişimi ve önceki EDA |
| [Veri hazırlama protokolü](docs/data-collection-protocol.md) | Bütünlük, temizleme, gruplama ve split |
| [Etiketleme rehberi](docs/labeling-guide.md) | Merkezi sınıf indeksleri ve şüpheli etiketler |
| [Teknik sözleşmeler](docs/contracts.md) | Manifest, Dataset, tahmin, checkpoint ve deney kayıtları |
| [Deney protokolü](docs/experiment_protocol.md) | Modeller, koşu matrisi, metrikler ve XAI |
| [Karar kaydı](docs/decisions.md) | Doğrulanmış bulgular, öneriler ve açık doğrulamalar |
| [Görev dağılımı](docs/task_assignments.md) | K1–K4 sahipliği ve teslim sırası |
| [Ortam ve Colab doğrulaması](docs/foundation-validation.md) | Temiz Windows ortamı, güvenli snapshot ve Colab raporu |

## Ortak altyapıyı doğrulama

Mevcut geliştirme ortamında repository kökünden `python -m pytest -q -rs` ve `python -m ruff check .` çalıştırın. Testler geçici dizinlerde sentetik PNG ve CSV dosyaları üretir. Gerçek veri veya eğitim gerektirmez. PyYAML ya da PyTorch bulunmadığında ilgili testlerin atlanma nedeni pytest çıktısında açıklanır.

`configs/` YAML dosyaları araştırma planıdır. Nihai eğitim için K1'in doğruladığı ve dondurduğu manifest ile validation pilotlarından çıkan eğitim ayarları gerekir. Veri kökü seçimi ve metadata kuralları [teknik sözleşmelerde](docs/contracts.md) yer alır.
