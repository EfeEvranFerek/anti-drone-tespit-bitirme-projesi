# A deneyi ana analizi

Efe Evran Ferek. Rapordaki A deneyi sonuçları bu klasörden gelir. `../analiz/` klasöründeki ikinci analiz
(Berkay Dal) ayrı bir kodla aynı karara varır; iki analiz `software/stereo/olcum.py` içindeki aynı üçgenleme
fonksiyonunu kullanır, yani üçgenleme adımı bağımsız olarak sınanmış değildir.

## Çalıştırma

```
python -m pip install numpy pandas scipy matplotlib opencv-python
python calistir_hepsi.py
```

Kayıtları `experiments/a_deneyi/` klasöründen okur, `sonuclar/` klasörünü yeniden üretir. Tohum sabittir.

| Dosya | İş |
| --- | --- |
| `calistir_hepsi.py` | Ana analiz ve dört duyarlılık koşusu |
| `analiz.py` | Analiz betiği (yöntem dosyanın başında, seçenekler `--help` ile) |
| `stereo_model.py` | Üçgenleme bağlantısı ve sayısal Jacobian |
| `sahte_veri.py`, `dogrula.py` | Betiğin sahte veriyle sınanması (`python dogrula.py 100`, ~2 dk) |
| `sonuclar/` | Özetler, nokta ve karar tabloları, üç grafik |

## Sonuç

Hata modeli deneyle **çelişmemektedir**; testin gücü düşük olduğu için model doğrulanmış sayılmaz.

| Koşu | σ_ref (mm) | RMS(n_i) | Kabul bandı | Karar |
| --- | --- | --- | --- | --- |
| **Ana: P1, dört tekrar** | 7,53 | 0,922 | 0,615–2,386 | geçti |
| P1 + 1 m kontrol tekrarları | 7,40 | 0,930 | 0,619–1,477 | geçti |
| P1, ilk tekrar hariç | 0,67 | 2,181 | 0,625–1,380 | kaldı |
| Protokol varsayımı | 3,00 | 1,410 | 0,622–1,318 | kaldı |
| Gövde boyu 82 mm | 7,53 | 0,915 | 0,615–2,386 | geçti |

- Testin gücü %16: hata modelin 1,5 katı olsaydı çoğu zaman fark edilmezdi.
- σ_d = 0,50 px, %95 güven aralığı 0,10–1,39 px. Buradaki σ_d iki kameranın **disparite** hatasıdır (varsayım 0,707 px).
  İkinci analizdeki `sigma_d` ise **kamera başına** hatadır (varsayım 0,5 px); ikisi karşılaştırılırken √2 ile çarpılır.
- İlk tekrarı atmak kararı değiştirir. Kontrol tekrarları σ_ref ≈ 7,3 mm verdiği için dört tekrar da kullanılmıştır.

## Betiğin sahte veriyle sınanması (100 deney / senaryo; deney sonucu değildir)

| Senaryo | Geçme oranı |
| --- | --- |
| Doğru model | %96 |
| Hata modelin 1,5 katı | %10 |
| Kalibrasyon ölçeği −%4 | %0 |
