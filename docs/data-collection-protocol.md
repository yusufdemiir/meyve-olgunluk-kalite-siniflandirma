# Veri erişimi, doğrulama ve split protokolü

K1, [veri envanterindeki](../data/README.md) Drive arşivlerini salt okunur kaynak olarak kullanır. Dış arşiv MD5'lerini kontrol eder, yalnız seçilen iç arşivleri ayrı çalışma alanına açar ve kapsamı özgün muz görüntüleriyle sınırlar. Kaynaktaki önceden artırılmış arşivler split girdisi olarak kullanılmaz. Ham dosyalar ve arşivler silinmez veya değiştirilmez. K1 görüntülerin okunabilirliğini, çözünürlük ve sınıf dağılımlarını, birebir tekrarları ve arşiv sayımlarını yeniden doğrular.

## Olgunluk

- `Ambon_Half_Ripe_Bottom_0001.jpg` gibi adlardan çeşit, evre, açı ve numara ayrıştırılır. Evre adı alt çizgi içerebilir. Ayrıştırılamayan veya kaynak etiketiyle çelişen adlar manuel incelemeye gider.
- Koruyucu başlangıç grubu, evre ve açıdan bağımsız `variety + number` ile kurulur. Çeşit küçük harfe çevrilir ve numaranın başındaki sıfırlar korunur. Örnek grup anahtarı `ambon_0001`. Bu anahtar doğrulanmış fiziksel meyve kimliği sayılmaz.
- Aynı başlangıç grubundaki üyeler ile pHash Hamming mesafesi 0 olan çiftler aynı grafikte bağlanır. Bağlantılı bileşenler nihai koruyucu grupları verir. Önceki 163 aday grup ve en büyük gruptaki 28 görüntü yeniden hesaplanır.
- pHash mesafesi ≤6 olan tüm çiftleri otomatik birleştirmeyin. Ön analizde bu kural 1784 görüntüyü tek bileşene bağladı. Şüpheli çiftler manuel incelenir ve kararları gerekçeleriyle kaydedilir.
- Bazı görüntülerde tarih damgası var. K1 kestirme öğrenme riskine karşı ortak bir temizleme yöntemi değerlendirir. Seçilen politika varsa bütün modellerde aynı çalışma görüntülerini üretir. Dönüşüm ve parametreler sürümlenir, ham görüntü bağlantısı korunur.

## Kalite

- K1 ham muz alt kümesindeki farklı etiketli 38 birebir aynı çifti yeniden tespit eder. Her iki taraftaki 76 görüntü beklenen çalışma manifestinden dışlanır ve dışlama CSV'sinde karşılıklı ilişki ve gerekçeyle kaydedilir. Ham dosyalar korunur. Yeniden sayım beklentiden saparsa manifest dondurulmadan önce bulgu çözülür.
- Kalan görüntülerde pHash Hamming mesafesi ≤6 olan çiftleri bağlayın. Geçişli bağlantılı bileşenler koruyucu grupları verir. K1 önceki 1011 grup ve en büyük gruptaki 9 görüntüyü yeniden hesaplar.
- `Class_A/image_276.jpg` ile `Class_B/image_152.jpg` ikilisi manuel incelenir. Yakın benzerlik otomatik silme veya yeniden etiketleme gerekçesi oluşturmaz. Gruplama, dışlama ve etiket inceleme kararları ayrı kaydedilir.

## Görev bazlı bölme ve kabul

1. K1 her görevi bağımsız olarak, split seed `42` ve hedef `train %70 / val %15 / test %15` ile böler. Sınıf dağılımlarını mümkün olduğunca koruyun. Grup bütünlüğü hedef yüzdelerden önceliklidir. Eğitim seed'i split'i değiştirmez.
2. K1 işlenen dosyaların SHA-256'larını, benzersiz örnek kimliklerini, kabul ve dışlama ayrımını, sınıf eşlemesini, grupların tek split'te kalmasını ve birebir/şüpheli tekrarların split sınırlarını denetler. Gerçekleşen sınıf ve split sayıları ile hedeflerden sapmaları raporlar.
3. K1 veri sürümünü ve dondurulmuş görev manifestlerinin hash'lerini ekibe iletir. K1 doğrulaması bitmeden nihai eğitim başlatılmaz. Sonraki split değişiklikleri ekip onayı ve yeni manifest sürümü gerektirir.
4. Veri artırma yalnız train üzerinde uygulanır. Test kümesi eğitim süresi, hiperparametre, threshold, prompt veya checkpoint seçimi için kullanılamaz.

pHash implementasyonu ve parametreleri, gruplu bölme algoritması ve deterministik tie-break kuralları üretimden önce belgelenir. İçe aktarma, dışlama ve lineage kuralları [teknik sözleşmede](contracts.md) tanımlanır.
