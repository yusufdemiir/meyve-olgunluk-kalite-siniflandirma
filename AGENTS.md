# P24 çalışma kuralları

- İşe başlamadan bu dosyayı, [teknik sözleşmeleri](docs/contracts.md) ve [görev sahipliğini](docs/task_assignments.md) oku. İşe göre [veri protokolünü](docs/data-collection-protocol.md), [etiket rehberini](docs/labeling-guide.md), [deney protokolünü](docs/experiment_protocol.md) ve [karar kaydını](docs/decisions.md) izle.
- Kendi görev alanında çalış. Başka geliştiricinin modülünü izinsiz değiştirme. Ortak sınıf eşlemesini, veri, çıktı veya checkpoint şemasını değiştirme. Gerekli sözleşme değişikliği için önce öneri sun.
- K1'in dondurduğu split'i kullan. Bağımsız split oluşturma ve test verisini eğitim, seçim veya ayarlama için kullanma.
- Gerekçesiz bağımlılık ekleme ve mevcut mimariyi gereksiz yere yeniden yazma. Büyük veri, ağırlık ve kimlik bilgilerini Git'e ekleme.
- Ders projesi için mevcut ortak altyapıyı kullan. Görev gerektirmedikçe yeni mimari katman, framework veya doğrulama sistemi ekleme.
- Her geliştirici kendi görevine özgü bağımlılıklarını çalışma ortamında doğrular. K3 gerçek geliştirme sırasında Colab/CUDA doğrulamasını yapar. [Ortam doğrulaması](docs/foundation-validation.md)
- Yalnız gerçekten yapılan deneyleri ve doğrulamaları raporla. Çalışmayan kodu başarılı gösterme.

- Ortak Python, konfigürasyon, bağımlılık ve entegrasyon testlerindeki değişiklikleri entegrasyon sorumlusunun incelemesine sun. Gerçek veri hazır olmadan entegrasyonu sentetik fixture ile doğrula.
- Koşu artefaktlarını yeni, benzersiz run dizininde ve run'a göre yollarla yayımla. Validation ve test dosyalarını ayrı tut. Test tahminini model ve deney ayarları dondurulduktan sonra üret. [Artefakt sözleşmesi](docs/contracts.md)
