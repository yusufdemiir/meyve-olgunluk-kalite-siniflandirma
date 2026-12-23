# K3 olgunluk optimizasyonu ve nihai eğitim parametreleri

## Veri ve karşılaştırma düzeni

[Önceki pilot raporunda](k3_validation_pilots.md) kalitede %98,69, olgunlukta %78,32 validation Macro F1 ölçüldü. Olgunlukta Half_Ripe sınıfının recall değeri %58,33, Ripe sınıfının recall değeri %69,57 idi. Bu çalışmada hedef, aynı veri üzerinde olgunluk görevindeki doğrulama performansını artırmak ve nihai EfficientNet-B0 eğitimlerinin parametrelerini seçmektir.

K1'in onaylı `k1-candidate-v1` olgunluk manifesti kullanıldı. Manifest SHA-256 özeti `6cd8fa2902deae45d290b1e629f29491fd8ecaa57fc7dde327f0829794e23d18` olarak doğrulandı. 1.376 eğitim ve 292 doğrulama görüntüsü aynı split ve merkezi sınıf sırasıyla kullanıldı. Test görüntüleri çıkarılmadı ve seçim yapılırken test tahmini üretilmedi.

| Sınıf | Train | Validation |
|---|---:|---:|
| Unripe | 288 | 60 |
| Half_Ripe | 344 | 72 |
| Ripe | 432 | 92 |
| Overripe | 312 | 68 |
| **Toplam** | **1376** | **292** |

Koşular önceden doğrulanmış Mac GPU ortamında (MPS, arm64, Python 3.13.2, PyTorch 2.14.1, TorchVision 0.29.1) sırayla çalıştırıldı. Önceki Colab T4/CUDA doğrulaması [ilk pilot raporunda](k3_first_quality_pilot.md) yer alır. 224 × 224 girdi, ImageNet ön ağırlıkları, batch boyutu 16, AdamW, sınıflandırıcı LR 0,001, özellik LR 0,0001, weight decay 0,0001 ve train'de %50 yatay çevirme sabit tutuldu. Altı epoch'luk ilk karşılaştırmalarda seed 42, erken durdurma sabrı 3 ve en yüksek validation Macro F1 checkpoint seçimi kullanıldı.

## 1. Katman dondurma karşılaştırması

EfficientNet-B0'ın son özellik bloğunun yanında, geriye doğru iki veya dört bloğun eğitilmesi sınandı. Daha fazla blok öğrenilen renk, doku ve şekil özelliklerinin hedef göreve uyarlanmasını sağlar ve eğitilebilir parametre sayısını artırır. Diğer özellik blokları donduruldu; dondurulan BatchNorm katmanlarının istatistikleri de değişmedi.

| Profil | Eğitilen son özellik bloğu | En iyi epoch | Validation Macro F1 | Accuracy | En iyi val loss | Süre (s) |
|---|---:|---:|---:|---:|---:|---:|
| Önceki referans | 1 | 5 | %78,32 | %78,42 | 0,7280 | 90,77 |
| İki blok (`deeper`) | 2 | 5 | %82,02 | %82,19 | 0,6841 | 93,76 |
| Dört blok (`deep4`) | 4 | 4 | %82,36 | %82,19 | 0,7372 | 169,95 |

| Profil | Run ID | Git commit |
|---|---|---|
| Referans | `4dc342a277d9418a911d83672c78632f` | `7a4c58932bc412affa238c7ab74ad8f3addce8be` |
| İki blok | `cc32722eea6f44ce98d9526d830cd70a` | `8c96701f1301ab7477a2db79694abf9e503ea710` |
| Dört blok | `38334ff8035943739dfba2eafeb9e021` | `8c96701f1301ab7477a2db79694abf9e503ea710` |

İki ve dört bloklu modellerin her biri 292 validation görüntüsünün 240'ını doğru sınıflandırdı. Dört bloklu model Half_Ripe sınıfında 47/72, iki bloklu model 43/72 doğru tahmin elde etti. Ripe sınıfında iki bloklu model 72/92, dört bloklu model 67/92 doğru tahmin yaptı. Dört bloklu model altıncı epoch'a kadar eğitim hatasını düşürmesine rağmen dördüncü epoch'taki Macro F1 değerini aşamadı.

## 2. Train sınıf ağırlıklandırması

Dört bloklu koşudaki eğitime yalnızca cross entropy sınıf ağırlıkları eklendi. Her ağırlık eğitim split'indeki toplam örnek sayısı / (sınıf sayısı × ilgili train sınıfının örnek sayısı) olarak hesaplandı. Böylece eğitim verisinde daha az örneğe sahip sınıfa daha fazla kayıp ağırlığı verildi. Validation loss bütün koşular için ağırlıksız cross entropy olarak hesaplandı.

| Sınıf | Train sayısı | Ağırlık |
|---|---:|---:|
| Unripe | 288 | 1,194444 |
| Half_Ripe | 344 | 1,000000 |
| Ripe | 432 | 0,796296 |
| Overripe | 312 | 1,102564 |

Bu ağırlıklar validation ve test dağılımından bağımsız olarak yalnızca eğitim manifestinden üretildi.

| Profil | En iyi epoch | Validation Macro F1 | Accuracy | En iyi val loss | Süre (s) |
|---|---:|---:|---:|---:|---:|
| Dört blok, ağırlıksız | 4 | %82,36 | %82,19 | 0,7372 | 169,95 |
| Dört blok, ağırlıklı | 4 | %81,62 | %81,51 | 0,7264 | 173,04 |

Ağırlıklı koşu `c7831aee25894dcdb5bc2c6549bdb6be` run ID ile aynı `8c96701f1301ab7477a2db79694abf9e503ea710` commit'inden tamamlandı. Half_Ripe doğru tahmin sayısı 47 ile aynı kaldı; Ripe doğru tahmin sayısı 67'den 64'e düştü. Bu deneyin sonucuna göre ağırlıksız cross entropy seçildi.

## 3. İkinci seed ile seçim ve epoch bütçesinin doğrulanması

Seed 42'de iki blok ve dört blok arasındaki en iyi Macro F1 farkı yalnız 0,34 yüzde puan olduğundan ikinci seed 123 ile iki ağırlıksız profil yeniden çalıştırıldı. Her iki koşuya 10 epoch üst sınırı ve 3 epoch sabır uygulandı. Adil profil karşılaştırmasında iki seed'in her biri için ilk 6 epoch içindeki en yüksek Macro F1 değerleri kullanıldı. Sonraki epoch'lar eğitim süresini ve erken durdurma politikasını değerlendirmek için ayrıldı. Profil seçimi iki seed'in ortalama Macro F1 değerine göre yapılır; eşitlikte daha az özellik bloğu eğitilen profil tercih edilir. Nihai deneylerde üç seed de kullanılacaktır.

| Profil | Seed 42 | Seed 123 (ilk 6 epoch) | Ortalama Macro F1 | Örneklem std. sapması |
|---|---:|---:|---:|---:|
| İki blok | %82,02 | %85,12 | **%83,57** | 2,19 yüzde puan |
| Dört blok | %82,36 | %81,85 | %82,10 | 0,36 yüzde puan |

Seed 123 koşularının tam eğitim sonuçları:

| Profil | Gerçekleşen epoch | En iyi epoch | Validation Macro F1 | Accuracy | Süre (s) | Run ID |
|---|---:|---:|---:|---:|---:|---|
| İki blok | 9 | 6 | %85,12 | %85,27 | 139,58 | `e7709bc1c4cb406b9b133224bce13ffb` |
| Dört blok | 10 | 7 | %83,24 | %83,22 | 267,72 | `d055006a0cde4705ac17a5250cdbfa2c` |

Her iki koşu `8c96701f1301ab7477a2db79694abf9e503ea710` commit'i ile tamamlandı. İki bloklu modelde altıncı epoch'tan başlayarak üç epoch boyunca iyileşme görülmedi ve eğitim dokuzuncu epoch'ta durdu. Dört bloklu model en iyi Macro F1 değerine yedinci epoch'ta ulaştı ve onuncu epoch'ta sabır sınırına erişti. İki bloklu modelin ilk altı epoch üzerinden iki seed ortalaması 1,47 yüzde puan daha yüksek olduğundan bu profil seçildi. Uzatılmış koşuların en iyi checkpoint'leri de aynı tercih ile uyumludur.

Seçilen iki bloklu profil, seed 42'de önceki tek bloklu pilota göre validation Macro F1'ı 3,70 yüzde puan artırdı (%78,32 → %82,02); doğru sınıflandırılan görüntü sayısı 229'dan 240'a yükseldi. Seed 123 doğrulamasında 249/292 doğru tahmin elde edildi. Bu son koşunun confusion matrix'i:

| Gerçek / Tahmin | Unripe | Half_Ripe | Ripe | Overripe |
|---|---:|---:|---:|---:|
| Unripe | 60 | 0 | 0 | 0 |
| Half_Ripe | 9 | 47 | 7 | 9 |
| Ripe | 0 | 2 | 79 | 11 |
| Overripe | 0 | 0 | 5 | 63 |

| Sınıf | Önceki pilot (seed 42) recall | İki blok (seed 42) recall | İki blok (seed 123) recall |
|---|---:|---:|---:|
| Unripe | %96,67 | %98,33 | %100,00 |
| Half_Ripe | %58,33 | %59,72 | %65,28 |
| Ripe | %69,57 | %78,26 | %85,87 |
| Overripe | %95,59 | %97,06 | %92,65 |

Seed 42'de Ripe sınıfı için recall artışı belirgindir. Half_Ripe en zor sınıf olmaya devam eder. Seed 123 ile gözlenen değerler modelin farklı eğitim başlangıçlarında değişebildiğini gösterir. Nihai deneyler üç seed üzerinden raporlanacaktır.

## 4. Nihai K3 eğitim ayarları

Olgunluk ve kalitenin validation pilotları tamamlandığından K3 tarafından seçilen ayarlar aşağıdaki şekilde sabitlendi. `configs/quality.yaml`, `configs/ripeness.yaml` ve `configs/ablation.yaml` içindeki bekleyen eğitim ayarları dolduruldu ve ortak konfigürasyon doğrulayıcısından geçirildi. Bu ortak dosya değişiklikleri entegrasyon sorumlusunun incelemesine sunulmaktadır.

| Parametre | Kalite | Olgunluk |
|---|---|---|
| Mimari ve ön ağırlık | EfficientNet-B0 / ImageNet1K V1 | EfficientNet-B0 / ImageNet1K V1 |
| Çıkış sayısı | 3 | 4 |
| Referans girdi | 224 × 224 RGB, letterbox | 224 × 224 RGB, letterbox |
| Sınıflandırıcı öğrenme oranı | 0,001 | 0,001 |
| Özellik bloğu öğrenme oranı | 0,0001 | 0,0001 |
| Eğitilen özellik bloğu | Son 1 blok + sınıflandırıcı | Son 2 blok + sınıflandırıcı |
| Batch size | 16 | 16 |
| Optimizer | AdamW, weight decay 0,0001, sabit LR | AdamW, weight decay 0,0001, sabit LR |
| Loss | Ağırlıksız Cross Entropy | Ağırlıksız Cross Entropy |
| Maksimum epoch | 10 | 10 |
| Early stopping | Validation Macro F1, patience 3 | Validation Macro F1, patience 3 |
| Augmentation | Train'de p=0,5 yatay çevirme | Train'de p=0,5 yatay çevirme |
| Checkpoint | En iyi validation Macro F1, eşitlikte ilk epoch | En iyi validation Macro F1, eşitlikte ilk epoch |
| Seed'ler | 42, 123, 3407 | 42, 123, 3407 |

Girdi ön işlemede en-boy oranı korunur. RGB gri letterbox rengi [128, 128, 128], bilinear yeniden boyutlandırma ve ImageNet kanal normalizasyonu kullanılır. Kalite ablasyonunda yalnız girdi boyutu değişir; her run için preprocessing boyutu da seçilen çözünürlükle eşleştirilmelidir. Batch 16 ile 128, 224 ve 384 pikselde sentetik ileri ve geri yayılım Mac GPU'da başarıyla çalıştırıldı. Bu kontrol gerçek eğitim metriği üretmez ve Colab'daki 384 px bellek ölçümü yerine geçmez.

## 5. Nihai koşu matrisi ve seçim protokolü

Nihai eğitimler ImageNet ön ağırlıklarından başlayacak, her görev ve seed için bağımsız koşu oluşturacaktır. Önceki pilotlar nihai sonuç matrisine dahil edilmez.

| Görev | Çözünürlük | Seed'ler | Koşu |
|---|---:|---|---:|
| Olgunluk referans | 224 | 42, 123, 3407 | 3 |
| Kalite referans / orta ablasyon | 224 | 42, 123, 3407 | 3 |
| Kalite düşük çözünürlük | 128 | 42, 123, 3407 | 3 |
| Kalite yüksek çözünürlük | 384 | 42, 123, 3407 | 3 |
| **Toplam** | | | **12** |

Her run'ın en iyi checkpoint'i yalnız validation Macro F1 ile seçilir. Test tahminleri nihai model ve deney protokolü dondurulduktan sonra üretilir. Bu aşamada nihai eğitimler başlatılmadı; seçilen parametreler ve uygulama ön koşulları hazırlandı.

## 6. Doğrulama ve pilot teslimi

K3 pilot testleri ve ortak altyapı testlerinden 150 test başarıyla geçti. Önceki yerel ortamda `scikit-image` eksikliği belgelenmiş üç K2 test modülü bu çalıştırmada dışarıda bırakıldı. Beş yeni gerçek run'ın tamamında artefakt sözleşmesi, checkpoint SHA-256 ve validation tahminlerinin manifestle 292/292 eşleşmesi doğrulandı.

En iyi olgunluk pilotunun run dizini `results/ripeness/efficientnet_b0_pilot/e7709bc1c4cb406b9b133224bce13ffb/` ve yerel teslim ZIP'i `results/k3-ripeness-tuned-e7709bc1.zip` olarak oluşturuldu. ZIP bütünlüğü doğrulandı. Önceki kalite seçiminin en iyi pilot paketi `results/k3-quality-pilot-3a6c9ee8.zip` olarak saklanır. Her iki paket özgün validation tahminlerini, run metadata'sını, eğitim geçmişini ve yeniden yüklenebilir checkpoint'i içerir.
