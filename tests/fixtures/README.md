# Sentetik test fixture'ları

Çalışma manifesti satırları ve tanımlı piksellerden oluşan küçük PNG görüntüleri test sırasında geçici dizinde üretilir. Fixture'lar yalnız entegrasyon sözleşmesini sınar. Araştırma verisi, model başarımı veya deney sonucu olarak kullanılamaz.

`platform_manifest.csv` Windows ve Colab arasında değişmeden taşınması gereken küçük bir sentetik CSV'dir. Dosya yolu ve görüntü hash'i bu bayt karşılaştırması için örnektir. Görüntü dosyası doğrulaması sentetik PNG üreten entegrasyon testinde yapılır.
