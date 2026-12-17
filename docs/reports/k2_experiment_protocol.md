# P24 · K2 İş 20 — Dondurulan deney parametreleri

K2, aşağıdaki dört deneyin model ve ön işleme parametrelerini mevcut validation sonuçlarına göre dondurdu. Nihai K1 veri sürümü için ekip onayı bekleniyor. İş 23 bu onaydan sonra başlayabilir. Seçilen koşuların kayıtlarında `test_protocol_frozen=false` korunuyor.

## Seçilen koşular

| Görev | Konfigürasyon | Run ID | Validation Accuracy | Validation Macro F1 |
|---|---|---|---:|---:|
| `ripeness` | SVM, RBF, `C=1`, `gamma=scale` | `657b5b3fb57f44d7bd86a3a1c7bc149f` | 0,8151 | 0,8147 |
| `quality` | SVM, RBF, `C=10`, `gamma=scale` | `16c3fd2c78b04c12bbdc9a6291c285ec` | 0,9704 | 0,9661 |
| `ripeness` | CLIP zero-shot, P2 | `aa696cb5e2d74b5c802313d13ff33d1a` | 0,4555 | 0,3465 |
| `quality` | CLIP zero-shot, P2 | `d7d9244bf8dc41cead5ca195d34ac21d` | 0,5089 | 0,3979 |

SVM seçimleri görev başına altı aday arasındaki en yüksek validation Macro F1 değerini aldı. Tam eşitlikte önce linear kernel, ardından daha küçük `C` tercih edilir. CLIP P2, olgunlukta 0,1800 ve kalitede 0,2167 Macro F1 alan P1’i geçti. Tam eşitlikte P1 tercih edilir.

### SVM

- K1'in RGB çalışma görüntüsünün uzun kenarı 256 piksele ölçeklenir. En-boy oranı korunur ve padding uygulanmaz. Küçültmede OpenCV `INTER_AREA`, büyütmede `INTER_LINEAR` kullanılır.
- HSV kanal histogramları 18/16/16 bin, uniform LBP `P=8`, `R=1` ve 10 bindir. HSV’nin her kanalı ve LBP histogramı ayrı L1 normalize edilir. Birleşik vektör 60 boyutlu `float32` dizidir.
- `StandardScaler` ve `SVC(probability=False, class_weight=None)` aynı pipeline içindedir. Mevcut modeller train verisiyle fit edilmiştir. Sigmoid kalibrasyonu train içindeki `StratifiedGroupKFold` ile yapılmıştır (`n_splits=5`, `shuffle=True`, seed 42, `ensemble=False`). Scaler her kalibrasyon fold’unda o fold’un eğitim kısmına fit edilmiştir. İki görevde de fold taraflarının grupları ayrı kalmış ve tüm sınıflar her iki tarafta yer almıştır.
- İş 23’te mevcut modeller doğrudan kullanılacak. Yeniden fit veya validation verisini train’e ekleme yok. Yüklemeden önce ekip içi güvenilir model kopyasının SHA-256 değeri denetlenir. Kaydedilen model ortamı scikit-learn 1.9.1 ve joblib 1.6.0 kullandı.

| Görev | Mevcut model yolu (repo köküne göre) | Doğrulanan SHA-256 |
|---|---|---|
| `ripeness` | `results/ripeness/svm/657b5b3fb57f44d7bd86a3a1c7bc149f/model.joblib` | `1f9a91dc3e14b6c078e1117f5c0fa59f57dd34d3b5eed850cc6205eb0d5a1bed` |
| `quality` | `results/quality/svm/16c3fd2c78b04c12bbdc9a6291c285ec/model.joblib` | `517477b707e7ffda098c533645a2312ff4132b6f351b0509efe14a76ac12ad50` |

SVM olasılık sütunları `classes_` üzerinden merkezi sınıf sırasına hizalanır. Karar `argmax` ile alınır. Eşitlikte en küçük merkezi sınıf indeksi seçilir.

### CLIP

- Model `openai/clip-vit-base-patch32`, revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`. Yerel `pytorch_model.bin` dosyasının doğrulanan SHA-256 değeri `a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f`.
- Modelin kendi `CLIPImageProcessorPil` ön işlemesi kullanılır. RGB görüntünün kısa kenarı bicubic ile 224’e ölçeklenir, orta bölgeden 224 × 224 kırpılır, piksel değerleri `1/255` ile ölçeklenir ve modelin kayıtlı kanal istatistikleriyle normalize edilir. Batch size 16, `eval()` ve `torch.inference_mode()` kullanılır. Fine-tuning uygulanmaz.
- Merkezi sınıf sırasındaki P2 logitlerine softmax uygulanır. `argmax` eşitliğinde küçük sınıf indeksi seçilir. CLIP softmax skorları kalibre edilmiş sınıf olasılıkları olarak yorumlanmaz.

P2 metinleri iki seçilen koşunun `prompts.json` dosyasından, merkezi indeks sırasıyla alınmıştır. Görsel betimlemeler veri seti etiketlerini yaklaşık temsil eder. `Class_A` görüntülerinde leke bulunabilir.

| Görev | Sınıf | P2 metni |
|---|---|---|
| `ripeness` | `Unripe` | A photo of an unripe banana with predominantly green peel. |
| `ripeness` | `Half_Ripe` | A photo of a partially ripe banana with green and yellow peel. |
| `ripeness` | `Ripe` | A photo of a ripe banana with predominantly yellow peel. |
| `ripeness` | `Overripe` | A photo of an overripe banana with extensive brown spotting or darkened peel. |
| `quality` | `Class_A` | A photo of a high-quality banana with relatively clean and intact peel. |
| `quality` | `Class_B` | A photo of a banana with minor surface blemishes or small brown spots. |
| `quality` | `Defect` | A photo of a defective banana with significant visible surface damage or discoloration. |

## Veri sürümü ve doğrulama

K1 teslim paketindeki `k1_teslim_adayi/manifest.csv`, `k1-candidate-v1` sürümüdür. Özgün CSV baytlarından yeniden hesaplanan SHA-256 `89b290723302f399a85b1b3e09a693ddda4c7d2915eb2e8b4f47d9c55e221783`.

| Görev | Train | Validation | Test |
|---|---:|---:|---:|
| `ripeness` | 1376 | 292 | 292 |
| `quality` | 789 | 169 | 169 |
| Toplam aktif kayıt | 2165 | 461 | 461 |

Dört koşunun `config.yaml`, `run.json`, `metrics.json` ve `predictions_val.csv` kayıtları karşılaştırıldı. Validation tahminlerinin örnek kimlikleri, etiketleri ve split bilgileri manifestle birebir eşleşti. Kayıtlı validation metrikleri CSV tahminlerinden yeniden hesaplanarak doğrulandı. Model dosyalarının hash'leri dosya baytlarından hesaplandı. Bu denetimde yalnız manifest ve mevcut artefaktlar okundu.

### K1 tesliminin bilinen sınırlılıkları

- Tartışmalı kalite etiketlerine sahip 76 birebir tekrar manifest dışında tutuldu. Kalan `Class_A/image_276.jpg` ve `Class_B/image_152.jpg` yakın çiftinin etiketleri değiştirilmedi.
- Tarih damgası, fon ve yüzey işaretleri için temizlik yapılmadı. K1 incelemesinde tarih görülen 208 fotoğraf bir alt sınırdır. Olgunluktaki 1177 yakın çift manuel incelenmedi.
- Olgunlukta 162, kalitede 1011 koruyucu grup var. Bunlar doğrulanmış fiziksel meyve kimlikleri değildir. K1’in grup ve birebir tekrar kontrolleri algısal sızıntı riskinin tümünü kapsamaz.
- Kalite görevi görüntü düzeyindedir ve karede birden fazla muz bulunabilir. Leke tek başına kalite sınıfını belirlemez. Etiketlerden iç kalite, sertlik veya gıda güvenliği sonucu çıkarılmaz.
- K1 raporunda kalite kataloğu ve arşiv toplamları arasında 1738/1748 farkı kayıtlıdır. Nedeni doğrulanmamıştır.

Kaynaklar K1 teslim paketindeki `BASLA_BURADAN.txt` ve `k1_teslim_adayi/LIMITATIONS.md` dosyalarıdır.

## İş 23 test protokolü ve onay koşulu

1. K1 ve ekip, kullanılacak nihai veri sürümünü ve manifestin tam SHA-256 değerini açıkça onaylar. Onaylanan manifestin sürümü/hash'i bu rapordan farklıysa uyumluluk ekipçe incelenene kadar test başlamaz. Bu rapor aday manifestin nihai kabulü anlamına gelmez.
2. Onaydan sonra yalnız tabloda belirtilen dört koşu, kayıtlı model dosyaları veya CLIP revision’ı ve sabit ön işlemleriyle değerlendirilir. Test verisi model, hiperparametre, prompt, preprocessing veya eşik seçimine girmez. Sonuçlar seçimleri yeniden açmaz.
3. Test split’inde olgunlukta 292, kalitede 169 örnek beklenir. Her koşu ayrı `predictions_test.csv` üretir. Tahminler `sample_id`, görev, split ve gerçek etiket üzerinden manifestle birebir eşleşir. Eksik, fazla, yinelenen kayıt veya geçersiz olasılık değerlendirmeyi durdurur. Validation çıktıları korunur.
4. Accuracy, Macro F1, Macro Precision, Macro Recall, sınıf bazlı precision/recall/F1 ve destek sayısı, Quadratic Weighted Kappa (QWK) ve confusion matrix raporlanır. Macro hesaplarına tüm merkezi sınıflar girer, sıfır paydada `zero_division=0` uygulanır. QWK merkezi indeks sırasını kullanır. Confusion matrix satırları gerçek sınıfı, sütunları tahmini gösterir.
5. `test_protocol_frozen` bu işte değiştirilmez. İş 23’te ekip onayı ve artefakt doğrulamasından sonra, test çıktılarını üretmeden önce işaretlenir.
