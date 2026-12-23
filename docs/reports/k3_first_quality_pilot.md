# K3 ilk kalite pilotu

## Kapsam ve ortam

K1'in ekipçe onaylanan `k1-candidate-v1` veri sürümü kullanıldı. Arşiv, kaynak manifest, türetilmiş kalite manifesti ve kullanılan 958 train/validation görüntüsü SHA-256 ile doğrulandı. Üç kalite sınıfında 789 train ve 169 validation görüntüsü işlendi. Test görüntüleri disk üzerine çıkarılmadı.

İlk gerçek pilot yerel Mac'in Apple GPU'sunda (MPS, arm64) tamamlandı. Python 3.13.2, PyTorch 2.14.1, TorchVision 0.29.1 ve NumPy 2.5.4 kullanıldı. Ardından aynı pilot Google Colab'da Tesla T4/CUDA üzerinde başarıyla tekrarlandı.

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

## Mac GPU üzerinde ölçülen sonuçlar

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

## Colab/CUDA pilotu

[K3 Colab notebook'u](https://colab.research.google.com/github/yusufdemiir/meyve-olgunluk-kalite-siniflandirma/blob/feature/deep-learning/notebooks/P24_K3_Pilot.ipynb) 23 Aralık 2026 tarihinde T4 runtime kullanılarak baştan sona çalıştırıldı. GPU üzerinde 512 × 512 matris çarpımı beklenen 512,0 sonucunu verdi. Sentetik eğitim ve checkpoint entegrasyon testi komutu dönüş kodu 0 ile tamamlandı. K1 release'i ve onaylı kalite manifestinin SHA-256 özeti doğrulandı; aynı 789 train ve 169 validation kaydı kullanıldı.

| Alan | Değer |
|---|---|
| Run ID | `09aab103ee1c48958ea35dbea0e18467` |
| Git commit | `ea0b82bb7740d0b20f8df3f5d025a4a729bc2964` |
| Kalite manifesti SHA-256 | `a83966a1c110e07032b02fefc5f1a2b1e62a5c5a3e6ff397ed02a753b7788b16` |
| GPU | Tesla T4 |
| Python / CUDA | 3.13.18 / 13.0 |
| PyTorch / TorchVision | 2.14.1+cu130 / 0.29.1+cu130 |
| scikit-learn / Pillow | 1.6.1 / 13.0.0 |
| Eğitim ve checkpoint doğrulama süresi | 44,15 saniye |

| Epoch | Train loss | Validation loss | Validation Macro F1 | Validation accuracy |
|---:|---:|---:|---:|---:|
| 1 | 0,5842 | 0,3300 | %81,93 | %85,80 |
| 2 | 0,2817 | 0,2328 | %87,46 | %89,94 |

İkinci epoch en yüksek validation Macro F1 değeriyle seçildi. `checkpoint_reload_verified=true` ve run durumu `completed` olarak doğrulandı. 169 validation görüntüsünün 152'si doğru sınıflandırıldı. Confusion matrix:

| Gerçek / Tahmin | Class_A | Class_B | Defect |
|---|---:|---:|---:|
| Class_A | 72 | 2 | 0 |
| Class_B | 12 | 24 | 2 |
| Defect | 0 | 1 | 56 |

Mac ve T4 koşularında eğitim ve doğrulama loss'ları iki epoch boyunca düşmüştür. Nihai pilot Macro F1 değerleri sırasıyla %89,10 ve %87,46'dır. Aynı seed altında kullanılan donanım, operatörler ve ortam sürümleri farklı olduğu için bit düzeyinde eşitlik beklenmez. İki koşu da Class_B'nin Class_A ile karışmasının iyileştirme için incelenmesi gereken önemli bir hata olduğunu göstermektedir. Bu pilotlar nihai deney sonucu değildir.

Colab dosya panelinde `/content/p24-k3-results/quality/efficientnet_b0_pilot/09aab103ee1c48958ea35dbea0e18467.zip` (14,39 MiB) oluşturuldu ve indirilmeye çalışıldı. Tarayıcı yerel dosya yolunu döndürmediğinden Colab ZIP'inin bilgisayarda saklandığı doğrulanamadı. Mac koşusunun yerel ZIP'i K4 pilot teslimi için kullanılabilir.

## Doğrulama ve teslim

- Sentetik K3 testleri geçti (2 test). Ortak ve K3 dahil 143 test geçti. Tam suite, mevcut yerel ortamda K2'ye özgü `scikit-image` eksikliği sebebiyle üç K2 test modülünü toplayamadı.
- Checkpoint SHA-256 kontrolü, `weights_only=True` ile yükleme, tensor anahtarları ve şekilleri, modelin yeniden kurulumu ve validation tahminlerinin yeniden elde edilmesi doğrulandı.
- Run dizini `run.json`, `config.yaml`, `training_history.csv`, `metrics.json`, `predictions_val.csv`, `checkpoint/metadata.json` ve `checkpoint/model.pt` dosyalarını içerir. Ağırlıklar ve diğer run artefaktları Git'e dahil edilmedi.

İlk K3 kalite pilotu ve K3'e özgü Colab/CUDA doğrulaması tamamlandı. Sırada validation pilotlarıyla eğitim ayarlarının seçilmesi, olgunluk pilotu, nihai referans eğitimleri ve kalite çözünürlük ablasyonu bulunuyor. Test tahminleri model ve deney ayarları dondurulduktan sonra üretilecektir.
