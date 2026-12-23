# K3 ilk kalite pilotu

## Kapsam ve ortam

K1'in ekipçe onaylanan `k1-candidate-v1` veri sürümü kullanıldı. Arşiv, kaynak manifest, türetilmiş kalite manifesti ve kullanılan 958 train/validation görüntüsü SHA-256 ile doğrulandı. Üç kalite sınıfında 789 train ve 169 validation görüntüsü işlendi. Test görüntüleri disk üzerine çıkarılmadı.

Gerçek pilot yerel Mac'in Apple GPU'sunda (MPS, arm64) tamamlandı. Python 3.13.2, PyTorch 2.14.1, TorchVision 0.29.1 ve NumPy 2.5.4 kullanıldı. Colab notebook'u açıldı ve T4 seçimi görüntülendi. Google oturumu gerektirdiğinden Colab/CUDA çalıştırması henüz doğrulanmadı.

| Alan | Değer |
|---|---|
| Run ID | `f14ee5ba6fff4ee6aae08862a7d268dd` |
| Eğitim kodu commit'i | `2ccefec4c05cc0b37adb1c67ec960df647053572` |
| Mimari | EfficientNet-B0, ImageNet ön eğitimi |
| Çözünürlük / seed | 224 × 224 / 42 |
| Batch / epoch | 16 / 2 |
| Optimizer | AdamW; son özellik katmanı 0.0001, sınıflandırıcı 0.001 |
| Eğitim ve checkpoint doğrulama süresi | 35,45 saniye |

İlk yerel koşu Python'un HTTPS sertifika doğrulamasında hata verdi ve `failed` olarak kaydedildi. Resmi PyTorch ağırlığı HTTPS üzerinden ayrı geçici önbelleğe indirildi. Hesaplanan SHA-256 özeti `7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934` resmi ağırlık adındaki `7f5810bc` önekiyle eşleşti. Yeni run ID ile eğitim başlatıldı.

## Ölçülen sonuçlar

| Epoch | Train loss | Validation loss | Validation Macro F1 | Validation accuracy |
|---:|---:|---:|---:|---:|
| 1 | 0,5784 | 0,3266 | %83,37 | %86,98 |
| 2 | 0,2772 | 0,2282 | %89,10 | %91,12 |

İkinci epoch, en yüksek validation Macro F1 değeriyle seçildi. Confusion matrix, satırlarda gerçek sınıf ve sütunlarda tahmin sırasıyla:

| Gerçek / Tahmin | Class_A | Class_B | Defect |
|---|---:|---:|---:|
| Class_A | 72 | 2 | 0 |
| Class_B | 10 | 26 | 2 |
| Defect | 0 | 1 | 56 |

169 validation görüntüsünün 154'ü doğru sınıflandırıldı. En sık hata Class_B görüntülerinin Class_A olarak tahmin edilmesiydi (10/38). Bu gözlem ileri validation pilotlarında incelenebilir. K4'ün leke odaklı açıklanabilirlik analizi için checkpoint kullanılabilir. Test metriği üretilmedi.

## Doğrulama ve teslim

- Sentetik K3 testleri geçti (2 test). Ortak ve K3 dahil 143 test geçti. Tam suite, mevcut yerel ortamda K2'ye özgü `scikit-image` eksikliği sebebiyle üç K2 test modülünü toplayamadı.
- Checkpoint SHA-256 kontrolü, `weights_only=True` ile yükleme, tensor anahtarları ve şekilleri, modelin yeniden kurulumu ve validation tahminlerinin yeniden elde edilmesi doğrulandı.
- Run dizini `run.json`, `config.yaml`, `training_history.csv`, `metrics.json`, `predictions_val.csv`, `checkpoint/metadata.json` ve `checkpoint/model.pt` dosyalarını içerir. Ağırlıklar ve diğer run artefaktları Git'e dahil edilmedi.

Bu iki epoch'luk koşu pilot olarak kaydedildi. Nihai referans ve çözünürlük ablasyonu parametrelerinin dondurulması, Colab/CUDA doğrulaması ve sonraki validation pilotları bekleniyor.
