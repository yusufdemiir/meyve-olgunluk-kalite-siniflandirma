# P24 teknik entegrasyon sözleşmeleri

Bu belge ortak arayüz taslağıdır. Görev tanımındaki sabit kurallar uygulanır. Burada önerilen yeni şema ayrıntıları [ekip onayına](decisions.md) sunulur.

## Ortak kodlama ve ortam

- CSV başlıklı, virgülle ayrılmış, UTF-8 BOM'suz ve LF satır sonlu yazılır. JSON da UTF-8 BOM'suz yazılır. Kimlik ve yollar string olarak, sayısal alanlar şemaya göre okunur.
- Yol işlemlerinde `pathlib` kullanılır. Veri ve sonuç kökleri konfigürasyon veya CLI ile verilir. Kullanıcıya özgü mutlak dizinler kodda yer almaz. Kayıtlı yollarda ayırıcı `/` olur. Mutlak yollar, sürücü ön eki, boş bileşen ve `.` veya `..` bileşenleri reddedilir. Çözümlenen yol ilgili kök içinde kalır. Büyük/küçük harf duyarsız çakışmalar veri hazırlamada yakalanır.
- Windows ve Google Colab desteklenir. Python, PyTorch/Torchvision ve bağımlılık sürümleri gerçek ortam testinden sonra sabitlenir.

## Veri manifesti

Her görev ve dondurulmuş veri sürümü için tek yetkili CSV kullanılır.

```csv
sample_id,task,dataset_id,relative_path,class_name,label,group_id,split,sha256
```

| Alan | Sözleşme |
|---|---|
| `task` | `ripeness` veya `quality`. Bir manifest tek görev içerir. |
| `dataset_id` | Önerilen kaynak kimlikleri `bananaid_v1` ve `banana_guava_quality_v2`. Hazırlama değişiklikleri ayrı `dataset_version` ile izlenir. |
| `sample_id` | Görevler arasında benzersiz ve deterministik. Önerilen biçim `<task>:<dataset_id>:<sha256>`. Buradaki SHA-256, seçilen iç arşiv köküne göre özgün POSIX yolunun UTF-8 özeti olarak hesaplanır. Unicode NFC uygulanır, harf büyüklüğü korunur. Kimlik split, çalışma dosyasının taşınması veya dönüştürülmesiyle değişmez. Yol normalizasyonu çakışırsa hazırlama durdurulur. |
| `relative_path` | Ortak veri kökünden, modellerin fiilen okuyacağı çalışma görüntüsüne göreceli yol. |
| `class_name,label` | [Merkezi sınıf eşlemesindeki](labeling-guide.md) birebir çift. `label` sıfır tabanlı tamsayıdır. |
| `group_id` | `<task>:<component_key>`. Anahtar görev içinde bir koruyucu bileşeni tanımlar. Grubun tüm üyeleri aynı kimliği paylaşır. Önerilen anahtar bileşendeki leksikografik en küçük `sample_id` değerinin hash bölümüdür. |
| `split` | `train`, `val` veya `test`. Bir koruyucu grup tek split'te yer alır. |
| `sha256` | `relative_path` ile açılan çalışma görüntüsünün baytlarından hesaplanan 64 küçük harfli hex karakter. |

Önerilen manifest yazımında satırlar `sample_id` artan sırada sıralanır. `split_manifest_hash`, dondurulmuş görev CSV'sinin **tam dosya baytlarının** SHA-256 özetidir. Tüketici CSV'yi yeniden serileştirmeden hash'i doğrular. K1 görev, veri sürümü ve hash'i birlikte yayımlar.

### Dosya kökeni ve dışlamalar

- Önerilen lineage CSV başlığı `sample_id,task,dataset_id,source_relative_path,source_sha256,relative_path,sha256,transform_id`. Manifestteki her görüntü için bir kayıt bulunur. Kaynak yol veri köküne göre ham/çıkarılmış kopyayı, çalışma yolu manifestte açılan dosyayı gösterir. Her iki içerik hash'i ilgili dosya baytlarından alınır. Dönüşümsüz kayıt `identity` değerini, diğer kayıtlar sürümlü temizlik tanımı ve parametrelerine çözümlenen bir `transform_id` değerini kullanır.
- Önerilen exclusion CSV başlığı `sample_id,task,dataset_id,source_relative_path,source_sha256,class_name,reason,related_sample_ids,review_notes`. Dışlanan görüntü başına bir satır bulunur. Çelişkili çiftlerin üyeleri karşılıklı kimliklerle kaydedilir. Birden fazla ilişkili kimlik `;` ile ayrılır. Exclusion CSV örnekleri çalışma manifestinde bulunmaz.
- K1 manifesti, lineage ve dışlama kayıtlarını, çalışma görüntüsü hash'lerini ve grup/split ayrımını doğrular. K2–K4 aynı dondurulmuş manifesti kullanır.

## Dataset ve DataLoader

| Alan | Tek örnek | Batch |
|---|---|---|
| `image` | RGB görüntüden `float32` tensor, `3 × H × W` | `float32` tensor, `N × 3 × H × W` |
| `label` | Tamsayı sınıf indeksi | `int64` tensor, `N` |
| `sample_id` | Manifestteki string kimlik | Batch sırasıyla uyumlu `N` string içeren liste veya dizi |

Tek örnek ve batch bu üç anahtarlı mapping ile sunulur. Batch tek görev ve giriş boyutuna aittir. Ortak çalışma dosyası, split, temizlik ve etiketler tüm modellerde aynıdır. SVM, RGB dosyadan kendi HSV/LBP özelliklerini çıkarır. CLIP kendi preprocessing ve normalizasyonunu, EfficientNet ImageNet normalizasyonunu kullanır. Veri artırma yalnız train üzerinde yapılır. Val/test dönüşümleri deterministiktir. Okunamayan örnek sessizce atlanmaz.

## Tahmin CSV'si

```csv
sample_id,task,split,y_true,y_pred,confidence,prob_0,prob_1,...
```

- Her dosya tek koşu, görev ve split içindir. `ripeness` için `prob_0`–`prob_3`, `quality` için `prob_0`–`prob_2` kullanılır. Sıra merkezi eşlemeye uyar ve `y_true` manifestteki `label` değeridir.
- Olasılıklar sonlu ve [0, 1] aralığındadır. Toplam için önerilen mutlak tolerans `1e-6`. Önerilen karar kuralı `y_pred` için en yüksek olasılık indeksini seçer, eşitlikte küçük indeksi kullanır. `confidence` tahmin edilen sınıfın dışa aktarılan olasılığına eşittir.
- SVM karar skorları olasılık olarak kaydedilmez. Olasılık üretimi/kalibrasyonu için yöntem K2 tarafından önerilir. Fit veya kalibrasyon train içinde yapılır, grup bütünlüğü korunur. Üretici SVM sınıf sırasını merkezi sıraya dönüştürür. CLIP softmax skorları kalibre edilmiş güven olarak yorumlanmaz.
- K4 tahminleri `sample_id` üzerinden manifestle birleştirir. Test örnekleri birebir eşleşir. Eksik, fazla veya yinelenen kimlik, görev/split/etiket uyuşmazlığı ya da geçersiz olasılık değerlendirmeyi durdurur.

## Checkpoint

Önerilen `schema_version: 2` biçiminde ağırlıklar tensorlardan oluşan model `state_dict` olarak yazılır. Aynı run içindeki `checkpoint/metadata.json` şu alanları içerir.

| Alan | İçerik |
|---|---|
| `schema_version,task,architecture,class_mapping` | Şema sürümü, görev, modeli aynı başlık ve çıkış boyutuyla yeniden kuran mimari tanımı ve merkezi ad-indeks eşlemesi. |
| `state_dict_path,state_dict_sha256` | Run dizinine göre ağırlık dosyası yolu ve dosya SHA-256 özeti. Ağırlık dosyası doğrudan `checkpoint/` içindedir. Örnek `checkpoint/model.pt`. |
| `input_resolution,preprocessing_config` | `[height,width]`, giriş ve değerlendirme ön işleme ayarları. |
| `training_seed,best_epoch,validation_metric` | Seed, önerilen bir tabanlı seçilen epoch ve metriğin `name`/`value` değerleri. |
| `dataset_version,split_manifest_hash,git_commit,experiment_config` | Veri sürümü, görev manifesti SHA-256, commit ve çözümlenmiş deney konfigürasyonu. |

Güvenilir metadata önce şema, görev, mimari, sınıf sırası, veri ve preprocessing uyumu açısından doğrulanır. Ağırlık hash'i yüklemeden önce karşılaştırılır. Mimari yerel, izin verilen yapıcıdan kurulur. Ağırlıklar kısıtlı, yalnız ağırlık okumaya izin veren yöntemle açılır ve tensor anahtarları ile şekilleri doğrulanır. Güvenilmeyen pickle nesneleri veya serileştirilmiş model örnekleri kullanılmaz. K3 yeniden yükleme doğrulamasından sorumludur. Dosya biçimi ve güvenli yükleyici ortamda doğrulanır.

## Deney kaydı

Her koşunun benzersiz `run_id` değeri ve bir JSON kaydı vardır. Phase 04'te uygulanan, ekip onayı bekleyen düzen `<results_root>/<task>/<model_name>/<run_id>/run.json`. Önerilen sonuç kökü `results/`. Bütün artefakt referansları ilgili run dizinine göredir.

```text
run_id/
    run.json
    config.yaml
    metrics.json
    predictions_val.csv
    predictions_test.csv
    training_history.csv
    checkpoint/
        model.pt
        metadata.json
    figures/
```

`create_run_directory` taşınabilir bir model adı ve UUID ile yeni dizin ayırır. Mevcut dizinle çakışma hata üretir. `save_predictions` mevcut dosyayı yalnız açık `overwrite=True` isteğiyle değiştirir. `run.json` zorunludur. Diğer dosyalar model türü ve deney planına göre eklenir. Zero-shot koşusu eğitim geçmişi ve yeni checkpoint olmadan tamamlanabilir. Yerel mutlak yollar runtime config/CLI ile verilir ve yayımlanan metadata'dan çıkarılır. Durum mesajlarındaki makineye özgü yollar da yayımdan önce ayıklanır.

| Alan | İçerik |
|---|---|
| `schema_version,run_id,model_name,task,seed,input_resolution` | Kimlik, seed ve `[height,width]`. Seed uygulanmıyorsa `null` ve `config.seed_reason`. Sabit çözünürlük uygulanmıyorsa çözünürlük `null` olabilir. Kalite ablasyonunda run seed'i ve seçilen kare çözünürlük zorunludur. |
| `dataset_version,split_manifest_hash,git_commit,config` | Veri ve kod referansları ile çözümlenmiş konfigürasyon. |
| `training_duration_seconds,hardware,python_version,library_versions` | Gerçek eğitim süresi, CPU/GPU ve ortam sürümleri. Zero-shot için eğitim süresi 0, süre ölçülemediyse `null`. |
| `validation_metrics,test_metrics` | Ölçülen metrik nesneleri. Henüz hesaplanmadıysa veya uygulanmıyorsa `null`. |
| `checkpoint_path,prediction_paths` | `checkpoint/metadata.json` veya `null`, split anahtarlarından `predictions_<split>.csv` yollarına eşleme. |
| `test_protocol_frozen` | Model, checkpoint seçimi ve deney ayarları dondurulduğunda üreticinin kaydettiği boolean. Test tahmini veya test metriği yayımlamak için `true` gerekir. |
| `status,status_detail` | `running`, `completed`, `failed` veya `interrupted`. Varsa hata veya kesinti nedeni. |

Kayıt koşu başında yazılır ve durum değişikliklerinde güncellenir. `completed` için koşunun planlanan çıktıları doğrulanmış olmalıdır. Başarısız ve yarıda kesilen kayıtlar saklanır ve tamamlanmış sonuçlara dahil edilmez. Nihai koşularda [deney protokolü](experiment_protocol.md) uygulanır.

## Phase 03 doğrulayıcıları ve platform davranışı

- `load_manifest` CSV şemasını ve kayıt tutarlılığını doğrular. `validate_manifest(records, final=True)` nihai teslimde her sınıfın her split'te temsil edilmesini de kontrol eder. `validate_manifest_files` ayrı dosya denetimidir. K1 tam içerik hash denetimini dondurma sırasında yapar. Tüketiciler dondurulan manifestin SHA-256 özetini ham dosya baytlarından doğrular ve gerekiyorsa `verify_hashes=False` ile yalnız dosya varlığı kontrolü yapar. Bayt eşitliği denetimi çalışma görüntüleriyle sınırlıdır. Ham tekrar, pHash ve veri hazırlama kontrolleri K1'e aittir.
- `match_predictions` açık görev/split alır ve manifest sırasına hizalanmış kayıt çiftleri döndürür. Phase 03 doğrulayıcısı önerilen `1e-6` toplam toleransını ve eşitlikte ilk merkezi indeksi seçen argmax kuralını uygular.
- Phase 04 JSON metadata şeması `schema_version=2` kullanır. v1 JSON kayıtları farklı referans kökü kullandığından v2 olarak yorumlanmaz. CSV v1 şema sürümü başlıkla tanınır. `validate_run_metadata`, `completed` durumunda ölçülmüş süre ve en az bir sayısal metrik arar. `validate_run_outputs(metadata, run_dir)` bildirilen tahmin dosyalarını ve varsa checkpoint metadata, run uyumu ve dosya hash'ini denetler. Gerçek koşunun tamamlandığını, metrik kaynağını ve tüm beklenen çıktıları üretici doğrular. Ağırlıkları güvenli yöntemle modele yükleme K3'e aittir.
- Veri kökü önceliği CLI, `P24_DATA_ROOT`, ardından yapılandırmadır. Göreli config kökleri açıkça verilen repository kökünden, CLI ve ortam değişkeni göreli kökleri çalışma dizininden çözülür. `manifest_path` veri köküne görelidir. `output_root` göreli ise repository köküne göre yorumlanır.
- Git'te `data/splits/**`, `data/manifests/**`, `data/processed/` altındaki CSV'ler ve platform fixture'ı için metin dönüşümü devre dışıdır. Dondurulmuş manifesti bayt olarak kopyalayın ve K1'in yayımladığı SHA-256 özetini doğrulayın.
- `seed_everything` Python, NumPy ve istenirse PyTorch RNG'lerini ayarlar. Deterministik mod PyTorch deterministik operatör denetimini ve cuDNN deterministik seçimini açar, benchmarking kapalı kalır. CUDA ortam gereksinimleri GPU başlatılmadan ayarlanır. Donanım, operatörler ve sürümler farklı olduğunda bit düzeyinde eşitlik beklenmez.

### Google Drive paylaşım yerleri

Drive hedef ağacı ve GitHub paylaşım sınırları [veri envanterinde](../data/README.md) tanımlıdır. Checkpoint içeren koşular tek run dizini olarak taşınır. Erişim yetkisi her ekip üyesi için ayrıca doğrulanır.
