# YOLO11n ile drone tespiti

Berkay Dal. Veri hazırlama, eğitim, değerlendirme ve alarm kuralı.

Veri setleri ve eğitilmiş ağırlıklar depoda yoktur (boyut ve lisans). Klasörün yeri `BEYSTAR_VERI` ortam
değişkeniyle verilir; verilmezse `veri/` kullanılır.

| Dosya | İş |
| --- | --- |
| `aot_indir.py`, `svanstrom_etiket_aktar.m` | AOT karelerini indirir; Svanström etiketlerini CSV'ye çevirir |
| `hazirla.py`, `hazirla_v2.py`, `hazirla_v3.py` | Veri setini kurar (v1, çok sınıflı v2, DUT ve Mendeley eklenmiş v3) |
| `egit.py` | Eğitim |
| `degerlendir.py` | Duyarlılık, kesinlik, AP50, yanlış alarm |
| `alarm_kurali.py`, `alarm_karar.py` | Alarm eşiği ve zaman penceresi, yalnız doğrulama setinde seçilir |
| `trt_olc.py` | TensorRT dönüşümü ve kare başına süre |
| `kendi_test.py`, `canli.py` | Kendi kameramızla test |

Sonuçlar: [sonuclar/](sonuclar/README.md).
Örnek kareler: [ornek_veri/](ornek_veri/README.md).

Gerekenler: `ultralytics opencv-python numpy`; `hazirla` betikleri için ayrıca `mcos-decoder openpyxl`.
