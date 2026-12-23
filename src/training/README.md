# training — K3

Pilotlar, train/validation döngüleri, checkpoint üretimi ve kalite ablasyonu.

Ortak [sözleşme](../../docs/contracts.md) ve [Python arayüzleri](../common/interfaces.py) kullanılır.

## İlk pilot: kalite, 224 px

[Colab notebook](../../notebooks/P24_K3_Pilot.ipynb) donanım doğrulamasını, K1 veri hazırlığını, sentetik kontrolü, eğitimi, validation sonuçlarını ve checkpoint teslimini adım adım gösterir.

Pilot, K1'in dondurduğu `k1-candidate-v1` sürümüyle çalışır. Test görüntüleri pilot için açılmaz. EfficientNet-B0 ImageNet ön ağırlıklarıyla başlatılır. İki epoch boyunca son özellik katmanı (öğrenme oranı 0.0001) ve yeni sınıflandırıcı (0.001) AdamW ile eğitilir; diğer özellik katmanları ve BatchNorm istatistikleri dondurulur. Batch boyutu 16, seed 42. Yalnız train'de %50 yatay çevirme uygulanır. Görüntüler RGB ve en-boy oranı korunmuş gri padding ile 224×224 boyuta getirilerek ImageNet kanal ortalaması ve standart sapmasıyla normalize edilir.

En yüksek validation Macro F1 checkpoint'i seçilir; eşitlikte ilk epoch alınır. K4 için ağırlık hash'i ve yeniden yükleme kontrolüyle birlikte `checkpoint/metadata.json` ve `predictions_val.csv` oluşturulur. Pilot değerleri nihai ayar önerisi değildir.

Notebook dışında çalıştırmak için (GPU ortamında, repo kökünden):

```bash
python -m pytest -q tests/integration/test_k3_pilot.py
python -m src.training.prepare_pilot_data --archive /path/to/K1_paylasim.zip --data-root /path/to/new-data
python -m src.training.pilot --data-root /path/to/new-data --device cuda
```

Her koşunun çıktısı ayrı bir `results/quality/efficientnet_b0_pilot/<run_id>/` klasöründedir. Colab'da bu klasörün ZIP'i indirilebilir. Eğitim sonucu olarak yalnız tamamlanmış gerçek koşular değerlendirilir.

## Parametre pilotları ve olgunluk

[İkinci K3 pilot raporu](../../docs/reports/k3_validation_pilots.md) kalite parametre karşılaştırmasını, seçilen ayarları ve olgunluk pilotunu içerir.

Kalitenin üç kontrollü pilotu:

```bash
python -m src.training.pilot --task quality --profile reference --data-root /path/to/quality-data --device cuda
python -m src.training.pilot --task quality --profile lower_lr --data-root /path/to/quality-data --device cuda
python -m src.training.pilot --task quality --profile deeper --data-root /path/to/quality-data --device cuda
```

Uzun kalite pilotu ve bağımsız olgunluk pilotu:

```bash
python -m src.training.pilot --task quality --profile reference --epochs 10 --data-root /path/to/quality-data --device cuda
python -m src.training.prepare_pilot_data --task ripeness --archive /path/to/K1_paylasim.zip --data-root /path/to/ripeness-data
python -m src.training.pilot --task ripeness --profile reference --epochs 6 --data-root /path/to/ripeness-data --device cuda
```

Mac GPU için `--device mps` seçilir. `smoke` varsayılan profili önceki iki epoch'luk ilk pilotu çalıştırmaya devam eder. `reference`, `lower_lr` ve `deeper` profillerinin ortak epoch üst sınırı 6 ve erken durdurma sabrı 3'tür. `--epochs` yalnız epoch bütçesini değiştirir. Sonuç ve checkpoint'ler görev bazında ayrı run dizinlerinde saklanır.

## Olgunluk parametre seçimi

[Olgunluk optimizasyonu ve nihai K3 ayarları](../../docs/reports/k3_ripeness_tuning_and_final_parameters.md) farklı katman dondurma seçeneklerini, train sınıf ağırlıklandırmasını ve iki seed'li validation karşılaştırmasını belgeler.

```bash
python -m src.training.pilot --task ripeness --profile deeper --seed 42 --epochs 6 --data-root /path/to/ripeness-data --device cuda
python -m src.training.pilot --task ripeness --profile deep4 --seed 42 --epochs 6 --data-root /path/to/ripeness-data --device cuda
python -m src.training.pilot --task ripeness --profile deep4 --seed 42 --epochs 6 --class-weighting --data-root /path/to/ripeness-data --device cuda
python -m src.training.pilot --task ripeness --profile deeper --seed 123 --epochs 10 --data-root /path/to/ripeness-data --device cuda
python -m src.training.pilot --task ripeness --profile deep4 --seed 123 --epochs 10 --data-root /path/to/ripeness-data --device cuda
```

`deep4` son dört özellik bloğunu, `deeper` son iki bloğu eğitir. Varsayılan loss ağırlıksız cross entropy'dir. `--class-weighting` seçeneği yalnız train sınıf frekanslarından hesaplanan dengeli ağırlıkları eğitim loss'una ekler. Validation loss her iki koşulda da ağırlıksızdır. `--seed` model eğitimi ve train artırmasını kontrol eder; K1 split değiştirilmez.

## Nihai 12 koşu

Nihai çalıştırıcı `configs/ripeness.yaml`, `configs/quality.yaml` ve `configs/ablation.yaml` içindeki çözümlenmiş eğitim ayarlarını kullanır. Her koşu bağımsız ImageNet ön ağırlıklarından başlar; üç olgunluk 224 px, üç kalite 224 px, üç kalite 128 px ve üç kalite 384 px koşusu oluşturulur. Çözünürlük değiştikçe preprocessing boyutu aynı çözünürlüğe ayarlanır. Test görüntüleri eğitim veya checkpoint seçimi için kullanılmaz.

```bash
python -m pytest -q tests/integration/test_k3_final.py tests/integration/test_k3_pilot.py
python -m src.training.final --quality-data-root /path/to/quality-data \
  --ripeness-data-root /path/to/ripeness-data --results-root results --device cuda
```

Mac GPU için `--device mps` kullanılır. Veri kökleri önceki `prepare_pilot_data` komutuyla hazırlanmış dondurulan train/validation dosyaları ve görev manifestini içermelidir. Sonuçlar `results/<task>/efficientnet_b0/<run_id>/` dizinleri altında tutulur. Her koşu doğrulandıktan sonra `results/k3_final_training_summary.json` güncellenir. Aynı commit, konfigürasyon, seed ve cihazla yeniden çalıştırmak doğrulanmış tamamlanmış koşuları tekrar eğitmez. Başarısız koşuların kayıtları saklanır. Eşzamanlı iki final çalıştırıcısını engelleyen `.k3-final-training.lock` dosyası normal tamamlanma veya yakalanan hata sonunda kaldırılır.

## Nihai test ve K4 teslimi

[Nihai test/XAI protokolü](../../docs/reports/k3_k4_test_protocol_proposal.md) ile [12 checkpoint aday kaydı](../../docs/reports/k3_test_freeze_candidate.json) test açılmadan önce ekip incelemesine sunulur. [Makine tarafından okunabilen protokol kaydı](../../docs/reports/k3_test_protocol.json) onay ve XAI örnekleme kuralını içerir. Protokol ekipçe onaylandıktan sonra iki ayrı komut kullanılır:

```bash
python -m src.training.final_test freeze --results-root results \
  --quality-data-root /path/to/quality-data --ripeness-data-root /path/to/ripeness-data \
  --protocol-record docs/reports/k3_test_protocol.json
python -m src.training.final_test evaluate --results-root results \
  --archive /path/to/K1_paylasim.zip --test-data-root /path/to/new-test-data --device cuda
```

Mac GPU için `--device mps` seçilebilir. İlk komut on iki doğrulanmış checkpoint'i, validation tahminlerini ve konfigürasyonları hash'leriyle sabitler; test görüntülerini okumadan XAI örnek ID'lerini kaydeder. İkinci komut ayrı test-only veri kökünde yalnız dondurulan test kayıtlarını çıkarır. Her koşu için `predictions_test.csv` ve `metrics_test.json` oluşturur ve `run.json` içindeki test alanlarını günceller. Validation tahminleri ve checkpoint dosyaları korunur. Yeniden çalıştırma var olan test tahmin dosyalarını doğrulayıp kullanır.

Onaylı [dondurma kaydı](../../docs/reports/k3_test_freeze.json) ve [tamamlanan K3 nihai test/K4 teslim raporu](../../docs/reports/k3_final_test_and_k4_handoff.md) on iki modelin gerçek test sonuçlarını, XAI referans checkpoint'lerini ve teslim dosyalarını belgeler.
