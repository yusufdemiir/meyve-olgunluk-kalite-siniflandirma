# Etiketleme rehberi

## Merkezi sınıf eşlemeleri

| Görev | Sınıf adı | İndeks |
|---|---|---:|
| `ripeness` | `Unripe` | 0 |
| `ripeness` | `Half_Ripe` | 1 |
| `ripeness` | `Ripe` | 2 |
| `ripeness` | `Overripe` | 3 |
| `quality` | `Class_A` | 0 |
| `quality` | `Class_B` | 1 |
| `quality` | `Defect` | 2 |

Bu tablo bütün geliştiriciler için sabittir. Klasörleri alfabetik sıralayarak indeks oluşturmak yasaktır. İlerideki merkezi Python modülü tabloyu doğrudan temsil eder. K1, içe aktarılan kaynak dizin adlarından bu kanonik adlara eşlemeyi belgeleyip doğrular.

## Kaynak etiketlerini kullanma

- Olgunluk sınıfları BananaID v1'deki dört olgunluk evresini temsil eder. Çeşit ve çekim açısı metadata ve gruplama için kullanılır. Bunlar hedef etiket değildir.
- Kalite sınıfları Banana and Guava Quality v2'nin muz görüntülerinde sağladığı üç kaynak etiketini temsil eder. Bir görüntü birden fazla muz içerebilir ve etiket görüntünün tamamına aittir. Bu etiketler gıda güvenliği, iç kalite veya fiziksel sertlik ölçümü olarak yorumlanamaz.
- Bağımsız fiziksel sınıf eşikleri ve görsel sınır vakaları için doğrulanmış yeni etiketleme ölçütü bulunmuyor. Görünüşe göre keyfî yeniden etiketleme yapılmaz. K1, şüpheli örneğin kaynak etiketi, ilişkili yolları, inceleme bulgusu, kararı ve gerekçesini kayıt altına alır.
- Kalitedeki farklı etiketli birebir çiftlerin her iki üyesi çalışma manifestinden dışlanır. Yakın benzer çiftler manuel incelenir. Kaynak dosyaların korunması ve dışlama koşulları [veri protokolünde](data-collection-protocol.md) tanımlanır.
- Kalite leke anotasyonları açıklanabilirlik deneyleri içindir. Bunlar merkezi kalite etiketlerini değiştirmez. Anotasyon örneklem büyüklüğü ve yöntem gerçek deneylerden önce belgelenir.
