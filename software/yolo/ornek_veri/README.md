# Örnek veri

YOLO modelinin eğitildiği ve sınandığı verinin nasıl göründüğünü gösteren 12 kare: 8'inde drone vardır, 4'ünde yoktur
(kuş, uçak, helikopter). Yalnızca örnektir; eğitim için yeterli değildir ve veri kümesinin tamamını temsil etmez.

![Örnek kareler](onizleme.png)

Yeşil kutu etiketi, köşedeki küçük resim drone'un büyütülmüş hâlini gösterir. `kareler/` içindeki resimlerde kutu çizili değildir.

| Kare | İçerik | Drone kutusu (uzun kenar) | Kullanıldığı küme |
| --- | --- | --- | --- |
| `V_DRONE_040_000155` | Yakın drone, açık gökyüzü | 92 piksel | eğitim |
| `V_DRONE_001_000150` | Drone, tarla ve orman önünde | 67 piksel | doğrulama |
| `V_DRONE_099_000155` | Drone, ağaçların üstünde | 53 piksel | doğrulama |
| `V_DRONE_044_000155` | Açık renkli drone, koyu gökyüzü | 47 piksel | eğitim |
| `V_DRONE_028_000155` | Küçük drone, bulutlu hava | 42 piksel | eğitim |
| `V_DRONE_046_000155` | Küçük drone, parçalı bulut | 35 piksel | eğitim |
| `V_DRONE_109_000165` | Beyaz drone, bulut ufukta | 36 piksel | eğitim |
| `V_DRONE_111_000160` | Uzak drone, orman önünde | 25 piksel | eğitim |
| `V_BIRD_019_000160` | Kuş | yok | doğrulama |
| `V_AIRPLANE_008_000160` | Uçak | yok | eğitim |
| `V_AIRPLANE_018_000154` | Uçak, uzakta | yok | yanlış alarm testi |
| `V_HELICOPTER_001_000150` | Helikopter | yok | eğitim |

**Biçim:** Kareler 640×512 piksel, gri tonlamalı JPEG'dir. `etiketler/` içindeki her satır bir kutudur:
`sınıf x_merkez y_merkez genişlik yükseklik`. Sınıf 0 drone'dur; değerler görüntü boyutuna bölünmüştür (0–1).
Drone bulunmayan karelerin etiket dosyası boştur.

**Kaynak:** F. Svanström, F. Alonso-Fernandez ve C. Englund, "A dataset for multi-sensor drone detection," *Data in Brief*,
c. 39, 107521, 2021, doi:10.1016/j.dib.2021.107521. Veri: <https://github.com/DroneDetectionThesis/Drone-detection-dataset>
(CC0 1.0). Videolardan kareler çıkarılmış, griye çevrilmiş, etiketler YOLO biçimine dönüştürülmüştür.

Projede kullanılan diğer veri setlerinden örnek konmamıştır; bir bölümünde üçüncü kişilere ait görüntüler vardır ya da
yeniden paylaşım koşulu açık değildir. Kaynak tablosunda internetten alındığı yazan Svanström videoları da seçilmemiştir.
