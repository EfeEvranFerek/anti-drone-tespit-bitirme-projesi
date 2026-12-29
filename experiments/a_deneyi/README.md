# A deneyi, 25 Aralık 2026

İki C270 ile tenis topunun uzaklığı ölçüldü, lazermetreyle karşılaştırıldı.
B = 1 m ve B = 0,25 m, dokuzar nokta, nokta başına 30 kare. B = 0,5 m ölçülmedi (tabloda satırları boş).

| Yol | İçerik |
| --- | --- |
| `olcum_B100/`, `olcum_B025/` | Kare kare ölçüm, özet ve `NOT.txt` (önce bu okunmalı) |
| `nokta_tablosu_9.csv` | Şerit metre ve lazer değerleri |
| `kontrol_lazer_*.csv`, `p1_lazer.csv` | Tekrar ölçümlerinin lazer değerleri |
| `stereo_B100/`, `stereo_B025/` | Kalibrasyon sonuçları |
| `bekleme_B100/`, `bekleme_B025/` | Bekleme (kayma) testleri |
| `ana_analiz/` | Ana analiz ve rapordaki sonuçlar: `python ana_analiz/calistir_hepsi.py` |
| `analiz/` | Bağımsız ikinci analiz: `python analiz/analiz.py` |

Ham kareler boyutları nedeniyle depoda yoktur.

## Analiz sonucu

Aşağıdaki sayılar ikinci analizdendir. Rapordaki değerler (bant 0,615–2,386, güç %16) `ana_analiz/` klasöründedir.

- Ana karar (σ_ref = 7,5 mm): RMS(n) 0,92; bant 0,59–1,59; |n| > 3 yok: geçti.
- P1'in ilk tekrarı atılırsa (σ_ref = 0,7 mm) RMS(n) 2,17 olur ve ölçüt sağlanmaz. Tekrar çiftleri 0,7 mm'yi desteklemiyor.
- Testin gücü düşük: hata modelin 1,5 katı olsa bu hesapla yalnız %34 olasılıkla yakalanır.
  σ_ref'in belirsizliği farklı ele alınınca bant 0,61–2,34, güç %16 çıkar; karar değişmez.

## Bilinen kısıtlar

- 0,25 m'de P2, P4, P9 ve P12'de lazer önden ölçtü; ham okumaya 86 mm eklendi.
- Bekleme sınırı (1 px) iki bazda da aşıldı. Kameralar birlikte kaydığı için devam edildi.
- P1 tekrarı 10 yerine 4 kez yapıldı.
