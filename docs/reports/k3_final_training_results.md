# K3 nihai EfficientNet-B0 eğitimleri

## Deney koşulları

K3'ün [validation tabanlı parametre seçimi](k3_ripeness_tuning_and_final_parameters.md) sonrasında `configs/ripeness.yaml`, `configs/quality.yaml` ve `configs/ablation.yaml` kullanılarak planlanan 12 nihai koşunun tamamı gerçekleştirildi. Eğitim kodu commit'i `904ce246720d4591890572c4799cc695be67db93` olarak kaydedildi. Her koşu ayrı ImageNet1K V1 ön ağırlıklarından başladı ve yeni bir run kimliği aldı. Pilot checkpoint'leri nihai modele başlangıç ağırlığı olarak kullanılmadı.

K1'in onaylı `k1-candidate-v1` veri sürümü, sabit manifest ve split atamaları korundu. Train ve validation dosyalarının SHA-256 doğrulaması yapıldı.

| Görev | Train | Validation | Manifest SHA-256 |
|---|---:|---:|---|
| Olgunluk | 1376 | 292 | `6cd8fa2902deae45d290b1e629f29491fd8ecaa57fc7dde327f0829794e23d18` |
| Kalite | 789 | 169 | `a83966a1c110e07032b02fefc5f1a2b1e62a5c5a3e6ff397ed02a753b7788b16` |

Tüm koşular aynı Mac GPU'da (MPS, arm64) sırayla yürütüldü. Python 3.13.2, PyTorch 2.14.1, TorchVision 0.29.1 ve NumPy 2.5.4 kullanıldı. Colab/T4 ortam doğrulaması [ilk pilot raporunda](k3_first_quality_pilot.md) kayıtlıdır. Nihai modellerin tamamı Mac GPU'da eğitildi.

Batch 16, AdamW, sınıflandırıcı LR 0,001, özellik LR 0,0001, weight decay 0,0001, ağırlıksız cross entropy, train'de yatay çevirme olasılığı 0,5 ve 10 epoch üst sınırı kullanıldı. Kalite modelinde son bir özellik bloğu ve sınıflandırıcı, olgunlukta son iki özellik bloğu ve sınıflandırıcı eğitildi. Validation Macro F1'ın kesin artış göstermediği üç epoch sonrasında eğitim durduruldu. En yüksek Macro F1 ile checkpoint seçildi; eşitlikte ilk epoch korundu. Kalite ablasyonunda yalnız girdi çözünürlüğü ve buna karşılık gelen letterbox boyutu değiştirildi.

## Seed bazında validation sonuçları

| Görev | Girdi (px) | Seed | Gerçekleşen epoch | En iyi epoch | Macro F1 | Accuracy | Süre (s) | Run ID |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Olgunluk | 224 | 42 | 10 | 10 | %82,72 | %83,22 | 145,07 | `0aae88dd8b9941d59db3f3e949a4e516` |
| Olgunluk | 224 | 123 | 9 | 6 | %85,12 | %85,27 | 133,13 | `a0183829a89346efbfb2397bd1d3e2dd` |
| Olgunluk | 224 | 3407 | 10 | 8 | %82,22 | %82,53 | 146,15 | `7b1ca9dac4564d46ba43dfea5fa00edb` |
| Kalite | 224 | 42 | 9 | 6 | %98,69 | %98,82 | 123,35 | `f1c41bb932f94329b443ec15294c178a` |
| Kalite | 224 | 123 | 10 | 8 | %96,72 | %97,04 | 145,57 | `18d21b71278a44ae9996891c739ac6d6` |
| Kalite | 224 | 3407 | 10 | 10 | %98,69 | %98,82 | 136,21 | `4f33e963c72b43bf89016e150da7f678` |
| Kalite | 128 | 42 | 9 | 6 | %98,04 | %98,22 | 85,73 | `1e3c46cae2d74d8294a679684f8aee7f` |
| Kalite | 128 | 123 | 10 | 10 | %98,02 | %98,22 | 117,85 | `e15698cb1c744a8f84db9c813c20cbdf` |
| Kalite | 128 | 3407 | 10 | 10 | %98,04 | %98,22 | 93,31 | `5ac7851512a947288ea2ee4b12e44e2d` |
| Kalite | 384 | 42 | 9 | 6 | %98,04 | %98,22 | 229,86 | `18f4b7b80a5846b2bb20983f839b34ba` |
| Kalite | 384 | 123 | 9 | 6 | %97,41 | %97,63 | 230,23 | `98c99e7addf94274bf99efafb1ab192f` |
| Kalite | 384 | 3407 | 10 | 7 | %97,41 | %97,63 | 281,06 | `339db535d63a43c487f708c9b87580dc` |

Süre eğitim ve checkpoint yeniden yükleme doğrulamasını içerir. 12 tamamlanan koşunun toplam ölçülen süresi 1867,51 saniye (yaklaşık 31,1 dakika). Tüm koşular dört saat sınırı içinde tamamlandı.

## Üç seed ortalaması ve çözünürlük karşılaştırması

Standart sapmalar örneklem standart sapmasıdır. Macro F1 ve accuracy değerlerinin standart sapması yüzde puan cinsindendir.

| Görev | Girdi (px) | n | Macro F1 ort. ± SS | Accuracy ort. ± SS | Süre ort. ± SS (s) |
|---|---:|---:|---:|---:|---:|
| Olgunluk | 224 | 3 | %83,35 ± 1,552 | %83,68 ± 1,426 | 141,45 ± 7,23 |
| Kalite | 224 | 3 | %98,03 ± 1,136 | %98,22 ± 1,025 | 135,04 ± 11,16 |
| Kalite | 128 | 3 | %98,04 ± 0,014 | %98,22 ± 0,000 | 98,96 ± 16,79 |
| Kalite | 384 | 3 | %97,62 ± 0,368 | %97,83 ± 0,342 | 247,05 ± 29,45 |

Olgunluk referansı üç seed üzerinden %83,35 ortalama Macro F1 ve %83,68 ortalama accuracy elde etti.

Kalite görevinde 128 ve 224 px koşullarının ortalama validation Macro F1 değerleri iki ondalıkta sırasıyla %98,04 ve %98,03, ortalama accuracy değerleri %98,22 oldu. 128 px koşuları 224 px koşularından ortalama %26,7 daha kısa sürdü. 384 px koşularında ortalama Macro F1 %97,62 ve accuracy %97,83, ortalama süre 247,05 saniye oldu. 128 px ile 224 px ortalamaları arasındaki Macro F1 farkı yalnızca yaklaşık 0,004 yüzde puandır. Bu validation karşılaştırmasında düşük çözünürlük daha kısa süreyle benzer başarı sağladı. Leke konumuna ilişkin açıklanabilirlik ve model karşılaştırması K4'ün XAI protokolüyle ayrıca değerlendirilecektir.

## Doğrulama, yeniden üretme ve teslim

- 12 benzersiz görev/çözünürlük/seed kombinasyonunun tamamı `completed` durumunda doğrulandı.
- Her bir checkpoint'in SHA-256 özeti, güvenli yeniden yüklenmesi ve validation tahminlerinin yeniden üretilmesi doğrulandı.
- Olgunluk koşularında 292/292, kalite koşularında 169/169 validation tahmininin manifestle birebir eşleşmesi kontrol edildi. CSV'lerden bağımsız olarak yeniden hesaplanan Macro F1 ve accuracy kayıtlarla eşleşti.
- 13 K3 sentetik ve deney matrisi testi geçti. Ortak altyapı ve K3 dahil 154 test geçti. Önceki yerel ortamda `scikit-image` eksikliği belgelenen üç K2 test modülü çalıştırma dışında bırakıldı.
- Her koşunun eğitim geçmişi, metadata, validation tahmin CSV'si, metrikleri ve checkpoint'i ayrı run dizininde saklandı.

Tekrar üretme komutu (repo kökünden, dondurulan kalite ve olgunluk veri kökleriyle):

```bash
python -m src.training.final --quality-data-root /path/to/quality-data \
  --ripeness-data-root /path/to/ripeness-data --results-root results --device mps
```

CUDA ortamında `--device cuda` seçilebilir. Eğitim kodu commit'i, manifest hash'leri ve konfigürasyonlar run metadata'sında tutulur.

`results/k3_final_training_summary.json` 12 run ve dört grubun ölçümlerini, `results/k3_final_training_runs.csv` seed bazlı tabloyu, `results/k3_final_training_groups.csv` grup ortalamalarını içerir.

Tüm 12 nihai checkpoint ile bu özetler `results/k3-final-training-12-runs.zip` içinde K4'e aktarılabilir. Model ağırlıkları ve diğer run artefaktları Git'e dahil edilmez. Test görüntüleri eğitim ortamına çıkarılmadı; test metriği ve tahmini üretilmedi. Nihai test değerlendirmesi, ilgili model ve deney ayarları ile ekip değerlendirme/XAI protokolü dondurulduktan sonra gerçekleştirilecektir.
