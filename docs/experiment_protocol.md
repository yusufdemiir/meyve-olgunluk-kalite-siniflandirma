# Deney protokolü

Her iki görev bağımsız yürütülür. Bütün modeller K1'in doğruladığı ve dondurduğu görev manifestleri, etiket ve ortak görüntü temizliğiyle çalışır. Bölme seed'i 42'dir. Eğitim seed'leri 42, 123 ve 3407'dir. Veri artırma yalnız train üzerinde uygulanır. Model ve konfigürasyon seçimi validation üzerinden yürütülür. Test yalnız nihai değerlendirme ve dondurulmuş modellerin hata/XAI analizi için açılır. Test değerlendirmesinden önce seçilen model ve checkpoint, preprocessing, SVM karar kuralı, CLIP prompt seti ve XAI analiz protokolü sabitlenir.

## Yöntemler

| Yöntem | Uygulama |
|---|---|
| Klasik baseline | HSV renk histogramı ve LBP doku özellikleri, SVM sınıflandırıcısı. Özellik üretimi ve SVM ayarları kaydedilir. Fit edilen preprocessing ve kalibrasyon train verisinden öğrenilir. |
| İnce ayarsız baseline | CLIP ViT-B/32 zero-shot. Model ağırlıkları eğitilmez. Ağırlık kimliği, metin istemlerinin tam metni, görevdeki sınıf sırası ve skor birleştirme yöntemi kaydedilir. Prompt seçimi test kullanmadan yapılır. |
| Ana model | ImageNet ön eğitimli EfficientNet-B0, PyTorch/Torchvision, transfer learning ve fine-tuning. Her görev kendi sınıflandırma başlığını kullanır. Referans girdi 224 × 224. |

## Planlanan EfficientNet koşuları

| Görev | Koşul | Girdi | Seed'ler | Koşu |
|---|---|---:|---|---:|
| `ripeness` | Referans | 224 × 224 | 42, 123, 3407 | 3 |
| `quality` | Referans ve orta ablasyon | 224 × 224 | 42, 123, 3407 | 3 |
| `quality` | Düşük çözünürlük | 128 × 128 | 42, 123, 3407 | 3 |
| `quality` | Yüksek çözünürlük | 384 × 384 | 42, 123, 3407 | 3 |
| | **Toplam** | | | **12** |

Tablo planı gösterir. Pilotlar ve baseline'lar 12 nihai derin öğrenme koşusuna dahil değildir. Ablasyon sadece kalite görevinde uygulanır. 224 px referansı aynı zamanda 224 px ablasyon koşuludur ve yeniden sayılmaz. En-boy oranı korunur. K1 ve K3, kare boyuta uyarlama ve padding ayrıntılarını deney öncesi belgeler. Çözünürlük dışındaki tasarım kararları mümkün olduğunca sabit tutulur ve zorunlu sapmalar raporlanır.

K3 öğrenme oranı, batch size, optimizer ayarları, epoch sayısı, early stopping ve katman dondurma politikasını train/validation pilotlarından sonra önerir. Bu değerler açıktır. Her eğitim koşusu en fazla dört saat sürer. Süre sınırında yarıda kesilen ve başarısız olan koşular durumlarıyla kaydedilir.

## Model seçimi ve değerlendirme

- Ana seçim ve checkpoint metriği validation macro F1-score'dur. Test kümesi hiperparametre, threshold, prompt, eğitim süresi veya checkpoint seçimine dahil edilmez.
- K4 her yöntem için test manifestiyle birebir eşleşen tahmin dosyalarını doğrular. Macro F1, accuracy, sınıf bazlı precision ve recall, confusion matrix ve Quadratic Weighted Kappa (QWK) raporlanır. Matris eksenleri merkezi sınıf sırasını izler. Önerilen hesaplama satırlarda gerçek, sütunlarda tahmindir. Macro F1 bütün sabit sınıfları içerir. Sıfır paydalı precision/recall politikası ve checkpoint eşitlik kuralı değerlendirmeden önce belgelenir.
- QWK için merkezi indeks sırası ağırlık hesabında kullanılır. Quality sınıfları arasındaki aralıkların fiziksel anlamı olduğu çıkarımı yapılmaz. Tanımsız metrikler nedenleriyle belirtilir.
- Birden fazla koşu varsa metrikler seed bazında, ardından ortalama ve standart sapma ile raporlanır. Önerilen tanım örneklem standart sapmasıdır. Dahil edilen koşular ve sayıları belirtilir. Tek koşuda standart sapma hesaplanmaz. Karşılaştırmalar görev içinde aynı split, veri sürümü ve metrik kurallarını kullanır.
- Run kaydında yöntem, seed, donanım, süre, ortam, konfigürasyon ve artefaktlar saklanır. Baseline ve zero-shot için yalnız gerçekleşen koşular raporlanır. [Teknik sözleşme](contracts.md)
- Koşu, `results/{task}/{model_name}/{run_id}/` içinde taşınır. `predictions_val.csv` ile `predictions_test.csv` ayrı dosyalardır. Model ve deney ayarları dondurulduğunda `run.json` içinde `test_protocol_frozen` işaretlenir. Nihai test tahminini bu adımın ardından üretin. Kalite ablasyonunda run çözünürlüğünü ve seed'i kaydedin.

## Açıklanabilirlik ve hata analizi

- K4 iki görevde de EfficientNet için Grad-CAM uygular ve başarısız örnekleri görsel olarak inceler. Grad-CAM görselleştirmesi tek başına nedensellik kanıtı sayılmaz.
- Kalitede manuel leke anotasyonları oluşturulur. Aynı görüntüde leke maskesi ile eşit alanlı rastgele bölge maskesi karşılaştırılır. Tahmin güvenindeki değişim ölçülür. Örneklem büyüklüğü, seçim kuralı, anotasyon, maske doldurma yöntemi, rastgele kontrol ve ölçülen sınıf skoru deneyden önce belgelenir.
- XAI ve hata analizinde görülen test sonuçları model veya hiperparametre seçimini yeniden açmaz.
