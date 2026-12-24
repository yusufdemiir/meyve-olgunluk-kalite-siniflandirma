# K3 nihai test değerlendirmesi ve K4 teslimi

## 1. Onay ve test öncesi dondurma

Proje sorumlusu [K4 XAI protokolünü](k3_k4_test_protocol_proposal.md) ekip adına açıkça onayladı. [Onay kaydı](k3_test_protocol.json), K2'nin seçilmiş SVM karar kuralı ve CLIP prompt setiyle birlikte test görüntüleri açılmadan önce sabitlendi. [K3 dondurma kaydı](k3_test_freeze.json) 12 nihai run'ın checkpoint SHA-256 değerlerini, doğrulanmış metadata ve konfigürasyon hash'lerini, validation tahminlerinin hash'lerini ve test öncesi XAI seçimlerini içerir.

- Eğitim commit'i `904ce246720d4591890572c4799cc695be67db93`.
- Dondurma commit'i `7c1b143`.
- Test değerlendirme commit'i `7c1b143e13a4eb37d7e6cba55ef5f4ce5371b41c`.
- Dondurma kaydı SHA-256 özeti `c327861a6f55122e9e6a094b5751695a133e4baa8d5ca367fe4ad6524ec30deb`.

Tüm model run kayıtlarında `test_protocol_frozen=true` test tahminlerinden önce işaretlendi. Olgunluk referansı seed 123 ve kalite referansı seed 42 olarak validation Macro F1 üzerinden seçildi; eşitlikte küçük seed kullanıldı. 40 olgunluk ve 30 kalite XAI örneğinin sample ID'leri seed 42 ile test tahminlerinden önce belirlendi.

## 2. Test verisi ve değerlendirme

| Görev | Veri sürümü | Test örneği | Görev manifest SHA-256 |
|---|---|---:|---|
| Olgunluk | k1-candidate-v1 | 292 | `6cd8fa2902deae45d290b1e629f29491fd8ecaa57fc7dde327f0829794e23d18` |
| Kalite | k1-candidate-v1 | 169 | `a83966a1c110e07032b02fefc5f1a2b1e62a5c5a3e6ff397ed02a753b7788b16` |

K1 release ZIP ve kaynak manifest hash'leri doğrulandı. Ayrı test-only çalışma köküne 461 test görüntüsü çıkarıldı ve tüm dosyaların SHA-256 özetleri kontrol edildi. Eğitim ve doğrulama dosyaları bu köke çıkarılmadı.

Her model aynı Mac GPU (MPS) üzerinde Python 3.13.2, PyTorch 2.14.1, TorchVision 0.29.1 ile güvenli `weights_only=True` yöntemi kullanılarak yeniden yüklendi. Checkpoint'teki çözünürlük, renk, padding ve ImageNet normalizasyonuyla `eval()` ve `torch.inference_mode()` çalıştırıldı. Model ağırlıkları ve validation tahminleri dondurma kaydıyla aynı kaldı. Tahminler merkezi sınıf sıralamasındaki softmax, argmax ve eşitlikte en küçük indeks kuralıyla üretildi.

## 3. Seed bazında gerçek test sonuçları

| Görev | Girdi (px) | Seed | n | Test Macro F1 | Test accuracy | QWK | Run ID |
|---|---:|---:|---:|---:|---:|---:|---|
| Olgunluk | 224 | 42 | 292 | %76,87 | %78,08 | 0,8764 | `0aae88dd8b9941d59db3f3e949a4e516` |
| Olgunluk | 224 | 123 | 292 | %74,04 | %75,34 | 0,8633 | `a0183829a89346efbfb2397bd1d3e2dd` |
| Olgunluk | 224 | 3407 | 292 | %79,03 | %80,14 | 0,8806 | `7b1ca9dac4564d46ba43dfea5fa00edb` |
| Kalite | 224 | 42 | 169 | %98,67 | %98,82 | 0,9923 | `f1c41bb932f94329b443ec15294c178a` |
| Kalite | 224 | 123 | 169 | %98,69 | %98,82 | 0,9922 | `18d21b71278a44ae9996891c739ac6d6` |
| Kalite | 224 | 3407 | 169 | %98,69 | %98,82 | 0,9922 | `4f33e963c72b43bf89016e150da7f678` |
| Kalite | 128 | 42 | 169 | %97,20 | %97,63 | 0,9847 | `1e3c46cae2d74d8294a679684f8aee7f` |
| Kalite | 128 | 123 | 169 | %97,31 | %97,63 | 0,9846 | `e15698cb1c744a8f84db9c813c20cbdf` |
| Kalite | 128 | 3407 | 169 | %96,70 | %97,04 | 0,9806 | `5ac7851512a947288ea2ee4b12e44e2d` |
| Kalite | 384 | 42 | 169 | %98,02 | %98,22 | 0,9884 | `18f4b7b80a5846b2bb20983f839b34ba` |
| Kalite | 384 | 123 | 169 | %96,78 | %97,04 | 0,9804 | `98c99e7addf94274bf99efafb1ab192f` |
| Kalite | 384 | 3407 | 169 | %96,74 | %97,04 | 0,9805 | `339db535d63a43c487f708c9b87580dc` |

## 4. Üç seed üzerinden test sonuçları

Standart sapma örneklem standart sapmasıdır. Macro F1 ve accuracy standart sapmaları yüzde puan, QWK standart sapmaları 0–1 ölçeğindedir.

| Görev | Girdi (px) | Koşu | Test Macro F1 ort. ± SS | Accuracy ort. ± SS | Macro Precision ort. | Macro Recall ort. | QWK ort. ± SS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Olgunluk | 224 | 3 | %76,65 ± 2,502 | %77,85 ± 2,405 | %76,59 | %77,40 | 0,8734 ± 0,0090 |
| Kalite | 224 | 3 | %98,68 ± 0,009 | %98,82 ± 0,000 | %98,45 | %98,96 | 0,9922 ± 0,0000 |
| Kalite | 128 | 3 | %97,07 ± 0,323 | %97,44 ± 0,342 | %97,47 | %96,77 | 0,9833 ± 0,0024 |
| Kalite | 384 | 3 | %97,18 ± 0,729 | %97,44 ± 0,683 | %96,75 | %97,76 | 0,9831 ± 0,0046 |

Olgunluk modelinin referans çözünürlükte validation Macro F1 ortalaması %83,35, test ortalaması %76,65 oldu. Bu held-out test kümesinde yaklaşık 6,71 yüzde puan fark ölçüldü. Görüntü düzeyinde ara evrelerin ayrımı açıklama ve hata analizi için önem taşır.

Kalite referansı 224 px çözünürlükte %98,68 test Macro F1 elde etti. 128 ve 384 px koşullarında bu değerler sırasıyla %97,07 ve %97,18 oldu. Üç çözünürlüğün validation ve test sonuçları, [nihai eğitim raporundaki](k3_final_training_results.md) ölçümlerle birlikte değerlendirilmelidir. XAI referans modeli seçimi ve eğitim ayarları test sonucu üzerinden yeniden açılmaz.

## 5. K4 referans modelleri ve hata matrisi

Referanslar validation seçiminden önce donduruldu. Olgunluk için seed 123, kalite için seed 42 kullanılır. K4'ün hata analizi ve Grad-CAM çalışması bu referanslara dayanır.

| Olgunluk gerçek / tahmin | Unripe | Half_Ripe | Ripe | Overripe |
|---|---:|---:|---:|---:|
| Unripe | 45 | 15 | 0 | 0 |
| Half_Ripe | 20 | 33 | 15 | 4 |
| Ripe | 0 | 7 | 83 | 2 |
| Overripe | 0 | 2 | 7 | 59 |

Olgunluk referansında Half_Ripe için 33/72 doğru sınıflandırma (%45,83 recall) görülür. Bu 39 hatanın 20'si Unripe, 15'i Ripe ve 4'ü Overripe yönündedir.

| Kalite gerçek / tahmin | Class_A | Class_B | Defect |
|---|---:|---:|---:|
| Class_A | 73 | 1 | 0 |
| Class_B | 1 | 37 | 0 |
| Defect | 0 | 0 | 57 |

Kalite referansında 167/169 doğru tahmin ölçüldü. Sınıflandırma başarısına ek olarak K4'ün leke maskeleme ve Grad-CAM analizleri, modelin karar verdiği görüntü alanlarını inceleyecektir. Yüzey leke anotasyonu K4 tarafından tahminlere bakılmadan hazırlanır.

## 6. K4 teslim içeriği ve doğrulama

Teslim ZIP'i ve SHA-256 doğrulama dosyaları [k3-test-v1 GitHub release'inde](https://github.com/yusufdemiir/meyve-olgunluk-kalite-siniflandirma/releases/tag/k3-test-v1) dağıtılır. ZIP'in SHA-256 değeri `41f70e67fc4aa27ceb1d24b92cda7a4388db7c767f8a8098f5aca465281e12e4` ve boyutu 181515231 bayttır. Tek dosya yüklemesi zaman aşımına uğradığı için orijinal ZIP on parçaya ayrıldı. Tüm `.part01`–`.part10`, `.sha256` ve `.parts.sha256` dosyalarını aynı dizine indirin. macOS/Linux üzerinde bu dizinde aşağıdaki komutlarla arşivi doğrulayın, birleştirin ve proje sonuç dizinine açın.

```bash
shasum -a 256 -c k3-k4-final-handoff.zip.parts.sha256
cat k3-k4-final-handoff.zip.part[0-9][0-9] > k3-k4-final-handoff.zip
shasum -a 256 -c k3-k4-final-handoff.zip.sha256
unzip k3-k4-final-handoff.zip -d /path/to/repo/results
```

Windows'ta Python ile parçalar sırayla birleştirilebilir. SHA-256 değeri `hashlib.sha256` ile aynı değerle karşılaştırıldıktan sonra arşiv `results/` altında açılır. Arşiv içindeki koşular mevcut artefakt yerleşimine uygun dizinlerde bulunur.

`k3-k4-final-handoff.zip` paketinde aşağıdakiler yer alır.

- 12 run dizini: checkpoint ağırlığı, checkpoint metadata, config, training history, validation ve test tahmin CSV'leri, validation ve test metrikleri, tamamlanmış run metadata'sı.
- K1'in iki görev manifesti, dondurma kaydı ve onaylı test/XAI protokolü.
- Validation ve test seed bazlı/grup bazlı CSV/JSON özetleri, test sınıf bazlı precision/recall/F1/destek CSV'si.
- `k3_k4_xai_samples.csv`: gözlem öncesi seçilmiş 70 sample ID, sınıf, görüntü yolu, group ID, görüntü SHA-256 ve referans run ID. Bu dosyada model tahminleri yer almaz.
- Nihai eğitim ve test raporları ve K4'ün model yükleme yönergesi.

12/12 run tamamlandı. Her olgunluk run'ında 292/292, her kalite run'ında 169/169 test tahmini manifestle eşleşti (toplam 2.397 tahmin). Test metrikleri prediction CSV'lerden yeniden hesaplanıp run metadata ve `metrics_test.json` ile karşılaştırıldı. Dondurulan checkpoint, konfigürasyon ve validation dosya hash'leri tekrar doğrulandı. Önceki K3 test hazırlığında 159 yazılım testi geçti; yerel ortamda `scikit-image` eksikliği bulunan üç K2 test modülü dışarıda tutuldu.

Teslim ZIP'indeki özet ve eğitim geçmişi CSV'lerinde ortak CSV sözleşmesine uygun LF satır sonu kullanılır. Dondurulan checkpoint, validation tahminleri, orijinal görev manifestleri ve test tahminleri özgün dosya baytlarıyla paketlenir.

K4, paket içindeki `<task>/efficientnet_b0/<run_id>` dizinine işaret eden `src.models.efficientnet.load_checkpoint(run_dir)` ile ağı yeniden kurabilir. `make_preprocessing(metadata["preprocessing_config"])` ile aynı görüntü dönüşümünü elde eder. Grad-CAM için hedef `model.features[-1]` ve orijinal tahmin sınıfıdır; açıklama sırasında gradyan hesabı açık tutulur. K1 gerçek görüntü dosyaları için [frozen veri release'i](https://github.com/yusufdemiir/meyve-olgunluk-kalite-siniflandirma/releases/tag/k1-veri-v1) kullanılır. Model dosyaları Git'e dahil edilmez.

K4, test görüntülerinin ayrı çalışma kökünü kendi ortamında K1 release ZIP'inden yeniden hazırlamak için repo kökünde aşağıdaki komutu kullanabilir. Hedef dizin yeni bir dizin olmalıdır; araç release, manifest ve her test görüntüsünün hash'ini doğrular.

```bash
python -c 'from pathlib import Path; from src.training.final_test import prepare_test_data; prepare_test_data(Path("/path/to/K1_paylasim.zip"), Path("/path/to/new-test-data"))'
```

Ardından `k3_k4_xai_samples.csv` içindeki `relative_path` ve `sha256` alanları bu veri kökünde kullanılabilir. Leke anotasyonunu hazırlayan kişi, model tahminlerine erişmeden örnek listesini ve orijinal RGB görüntüleri kullanır.

K3'ün model eğitimi, test tahmini, kendi metrik kontrolü ve K4 model/artefakt teslimi tamamlandı. K4'ün leke anotasyonu, Grad-CAM, maskeleme ve K2 ile ortak karşılaştırması ilgili rolün devam eden işleridir. K2'nin `k2-model-v1` release paketinde validation tahminleri bulunur; `predictions_test.csv` dosyası bulunmadığı doğrulandı. Ortak nihai karşılaştırma için K2'nin dondurulan seçimlerle üretilen test tahminleri ve metadata teslimi gereklidir.
