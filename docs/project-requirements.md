# Proje gereksinimleri

P24, muz görüntülerinden olgunluk (`ripeness`) ve kalite (`quality`) sınıflandırmasını kapsar. Her görev için ayrı model eğitilir ve değerlendirilir. Veri setleri tek bir sınıflandırma probleminde birleştirilmez ve görevlerin etiketleri birbirinin yerine kullanılmaz. Kalite sınıfı görüntü düzeyindedir. Sistem için gıda güvenliği, iç kalite veya fiziksel sertlik ölçümü iddia edilmez. Hazırlıktan sonraki geliştirme süresi 10 gündür.

## Teknik ve akademik kabul ölçütleri

- Veri üzerinde en az bir derin öğrenme modeli eğitin veya fine-tuning yapın. Bir klasik yöntem ve ince ayarsız hazır bir modelle karşılaştırın.
- En az üç koşullu bir ablasyon yapın. Ayrı train, validation ve test kümeleri kullanın.
- En az iki uygun değerlendirme metriği kullanın. Mümkünse üç seed ile ortalama ve standart sapma raporlayın. Projeye özgü metrikler [deney protokolünde](experiment_protocol.md) listelenir.
- Veri kaynağını, lisansı ve bölme yöntemini belgeleyin. Sızıntı kontrolünün sonucunu ve başarısız örnekleri görsel olarak raporlayın.
- GitHub üzerinden tekrarlanabilir çalışma sağlayın. Requirements, seed, donanım ve eğitim sürelerini raporlayın.
- IEEE konferans şablonunda iki sütunlu, kaynaklar dahil en fazla altı sayfalık bildiri hazırlayın. IEEE stilinde en az 10 akademik kaynak, kod ve veri erişilebilirliği ve yapay zekâ beyanı ekleyin.
- Hazır notebook kopyalamak, yalnız inference yapmak ve ticari API kullanmak gereksinimi karşılamaz.

[K1–K4 görev sınırları](task_assignments.md) sahipliği ve teslimleri tanımlar. Her üye kendi teknik raporunu ve bildirideki ilgili bölümü hazırlar.
