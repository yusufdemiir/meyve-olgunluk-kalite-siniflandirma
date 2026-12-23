# K3 nihai test ve onaylanan K4 XAI protokolü

## Test öncesi durum

[Deney protokolü](../experiment_protocol.md), nihai test değerlendirmesinden önce model/checkpoint, preprocessing, K2 SVM karar kuralı, CLIP prompt seti ve K4 XAI analiz protokolünün sabitlenmesini gerektirir. K1 veri sürümü ekipçe onaylandı. K2'nin SVM karar kuralı, kalibrasyon politikası ve CLIP prompt seti [K2 deney raporunda](k2_experiment_protocol.md) kayıtlı. K3'ün on iki nihai checkpoint'i [K3 eğitim raporunda](k3_final_training_results.md) belgelendi.

Proje sorumlusu bu XAI protokolünü ekip adına açıkça onayladı ve 12 modelin nihai test değerlendirmesine geçilmesini istedi. Onay ve metrik kuralları [k3_test_protocol.json](k3_test_protocol.json) dosyasında kayıtlıdır. Aşağıdaki seçimler test görüntüleri açılmadan önce validation ölçümleri ve dondurulmuş manifest metadata'sı üzerinden yapılır.

## K3 test değerlendirmesi

- K1'in `k1-candidate-v1` sürümündeki iki görev manifestinin orijinal SHA-256 değerleri korunur.
- 12 nihai checkpoint'in tamamı test edilir. Her model için eğitimde seçilen validation checkpoint'i, eğitim konfigürasyonu, sınıf sırası ve letterbox preprocessing bilgisi kullanılır. Ağırlık ve metadata hash'leri testten önce kayıt altına alınır.
- Her görev için `eval()` ve `torch.inference_mode()` ile tek geçiş yapılır. Random augmentation kullanılmaz. Merkezi sınıf sırasındaki softmax olasılıkları, argmax tahmini ve tahmin edilen sınıfın olasılığı kaydedilir. Eşitlikte küçük merkezi indeks seçilir.
- Olgunlukta her koşu 292, kalitede her koşu 169 test kaydına birebir karşılık gelir. Test dosyaları validation dosyalarından ayrıdır.
- Accuracy, Macro F1, Macro Precision, Macro Recall, sınıf bazlı precision/recall/F1/destek, confusion matrix ve QWK hesaplanır. Macro ortalamaya tüm merkezi sınıflar dahildir. Sıfır paydada 0 kullanılır. QWK tanımsızsa null ile raporlanır. Confusion matrix satırları gerçek, sütunları tahmin edilen sınıfı gösterir. Üç seed üzerinden ortalama ve örneklem standart sapması hesaplanır.

## Onaylanan K4 açıklanabilirlik protokolü

1. **Model seçimi.** XAI referansı her görevde 224 px koşuları arasındaki en yüksek validation Macro F1 checkpoint'idir. Eşitlikte en küçük seed kullanılır. Olgunluk referansı seed 123, run `a0183829a89346efbfb2397bd1d3e2dd`; kalite referansı seed 42, run `f1c41bb932f94329b443ec15294c178a`. Test sonucu bu seçimi değiştirmez.
2. **Grad-CAM.** EfficientNet-B0'ın `model.features[-1]` son özellik katmanı hedeflenir. Her görsel için modelin özgün görüntüdeki tahmin sınıfı kullanılır. K1'in gerçek çalışma görüntüsü ve checkpoint'teki preprocessing kullanılır. Kalitede leke maskeleme örneklemi ile olgunlukta her sınıftan 10 örnek, seed 42 ile sınıf katmanlı olarak örneklenir. Her görev için ayrı `random.Random(42)` oluşturulur, merkezi sınıf sırasıyla artan sample ID listesinden tekrarsız seçim yapılır. Örnek ID listesi test tahminlerinden önce belirlenir. Yanlış tahminlerin hata analizi, dondurulmuş modellerin sonuçları saklandıktan sonra yürütülür.
3. **Leke maskeleme.** Kalite test manifestinden `Class_A`, `Class_B` ve `Defect` başına 10 görüntü (toplam hedef 30) seed 42 ile deterministik olarak seçilir. Sınıf sırası ve sıralanmış sample ID evreni sabittir. K4, tahminlere bakmadan orijinal RGB görüntüde görünür leke bölgelerini ve uygun meyve yüzeyini elle işaretler. Leke bulunmayan örnekler veya geçerli eşit alanlı kontrol üretilemeyen örnekler, paired maskeleme analizinden nedenleriyle çıkarılır; tam test sınıflandırma değerlendirmesinde yer alırlar.
4. **Kontrol ve skor.** Leke maskesi ve eşit alanlı, lekelerle kesişmeyen rastgele kontrol maskesi meyve yüzeyinde uygulanır. Kontrol aynı maske şeklini yüzey içinde öteleyerek seed 42 ile seçilir. Orijinal RGB'deki maske dolgusu nötr gri [128, 128, 128] olur; her varyanta checkpoint'in preprocessing'i aynen uygulanır. Ölçüt, aynı görüntünün gerçek sınıf softmax skorundaki düşüştür. Eşlenik leke-kontrol farkı ve geçerli örnek sayısı raporlanır.
5. **Yorum.** Grad-CAM karar bölgesi göstergesidir; maskeli karşılaştırma, gerçek sınıf skorunun belirlenen lekeye duyarlılığını inceler. K4 hata analizi ve açıklanabilirlik sonuçlarını model seçimini yeniden açmadan raporlar.

K4 uygulaması, görsel anotasyon ve tüm yöntemlerin ortak karşılaştırılması K4 sorumluluğundadır. K3 tesliminde yeniden yüklenebilir 12 checkpoint, ön işleme metadata'sı, validation/test tahminleri, run kayıtları, manifestler ve bu seçim bilgileri bulunacaktır.
