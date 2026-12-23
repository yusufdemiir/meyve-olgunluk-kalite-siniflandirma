# K1 ve K2 teslimleri

K1'in veri hazırlama ve yükleme kodları [K1 release](https://github.com/yusufdemiir/meyve-olgunluk-kalite-siniflandirma/releases/tag/k1-veri-v1) paketinden [`src/data/k1/`](../../src/data/k1/) altına alındı. Paket içi importlar ve harici K1 paketini doğrulama yolu repo kullanımına uyarlandı. Veri, metadata girdileri ve doğrulama raporları `K1_paylasim.zip` içinde bulunur.

K2'nin [baseline kaynakları](../../src/baselines/) ile [validation protokolü](k2_experiment_protocol.md) depodadır. [K2 release](https://github.com/yusufdemiir/meyve-olgunluk-kalite-siniflandirma/releases/tag/k2-model-v1) içindeki `K2_K3_devir.zip`, validation tahminlerini, metrikleri ve kurulum komutlarını içerir. Nihai test çıktılarının durumu ayrıca doğrulanmalıdır.

## K1 verisini açma

1. Release sayfasındaki `K1_paylasim.zip` dosyasını çalışma alanına açın. `BASLA_BURADAN.txt` dosyasındaki K1 kurulum ve veri doğrulama adımlarını kullanın.
2. Birleşik kaynak manifesti `K1_paylasim/k1_teslim_adayi/manifest.csv`, görüntü kökü ise `K1_paylasim/data/kullanilacak_veriler/`. 3.087 aktif kayıt içeren `k1-candidate-v1` sürümü ekip tarafından nihai deneyler için dondurulmuştur. [Onay kaydı ve manifest hash'leri](../decisions.md#approved--k1-veri-s%C3%BCr%C3%BCm%C3%BC-ve-split-dondurma).
3. K2 validation komutlarını devir paketindeki `BASLA_BURADAN.md` üzerinden çalıştırın. Mevcut K2 komutları, orijinal birleşik manifesti ve onun yanındaki `dataset.py` modülünü kullanır.

## Görev manifestlerini hazırlama

K3/K4 tarafından kullanılan ortak manifest doğrulayıcısı dosya başına tek görev bekler. Aşağıdaki komut K1'in yayımladığı dosyanın hash'ini doğrular ve satırlarını görev bazında ayırır. Üretilen CSV'lerde ortak şemaya uyması için grup kimliklerine görev ön eki eklenir. Grup üyeliği, örnek kimlikleri, etiketler ve split atamaları korunur. Komut, daha önce oluşturulmamış bir çıktı dizini bekler.

```bash
python -m src.data.k1.export_manifests \
  --manifest /path/to/K1_paylasim/k1_teslim_adayi/manifest.csv \
  --manifest-sha256 89b290723302f399a85b1b3e09a693ddda4c7d2915eb2e8b4f47d9c55e221783 \
  --output-dir /path/to/K1_paylasim/data/kullanilacak_veriler/splits
```

Örnekte çalışma veri kökünün `splits/` dizininde `ripeness.csv`, `quality.csv` ve kaynak ve türetilen CSV hash'lerini içeren `manifest_hashes.json` üretilir. Hash'leri [onay kaydındaki](../decisions.md#approved--k1-veri-s%C3%BCr%C3%BCm%C3%BC-ve-split-dondurma) değerlerle doğrulayın. YAML planlarındaki manifest yolları veri köküne göre çözülür. Gerçek veri kökünü `P24_DATA_ROOT` ya da çalışma ayarıyla `olgunluk/`, `kalite/` ve türetilen `splits/` dizinlerini içeren çalışma dizinine yönlendirin. Eğitim planlarında sürüm `k1-candidate-v1` olarak kaydedildi.

## Veri hazırlama kodunu çalıştırma

Arşivdeki metadata snapshot'ı ile aday split'i ayrı bir çıktı dizininde yeniden üretmek için `python -m src.data.k1.build_split --inputs-dir /path/to/K1_paylasim/k1_teslim_adayi/inputs --output-dir /path/to/new-output` komutunu kullanın. Aday paketi kontrol etmek için `python -m src.data.k1.validate --bundle /path/to/K1_paylasim/k1_teslim_adayi --data-root /path/to/K1_paylasim/data/kullanilacak_veriler --report /path/to/new-report.json` komutunu kullanın.
