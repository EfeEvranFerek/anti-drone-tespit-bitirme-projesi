# YOLO11n sonuçları (v3)

Açık veri setleriyle bilgisayarda yapılan testlerin sonuçlarıdır; gimbal ve sistemin kendi kamerası (OV9281) bu testlerde yoktur.

| Ölçü | Sonuç |
| --- | --- |
| Test kümesi | Drone videolarından 53.341 kare (50.517'sinde drone var), ayrıca 33,4 dakika drone içermeyen video |
| Duyarlılık, bütün boylar (güven ≥ 0,33, IoU ≥ 0,5) | %89,7 |
| Kesinlik / AP50 | %94,9 / 0,933 |
| Duyarlılık, hedef ≥ 64 piksel | %94,98 (30.643 / 32.263) |
| Yanlış alarm, kanıt biriktirme kuralıyla | 0,09 adet/dk (33,4 dakikada 3) |
| Alarma kadar geçen süre, ortanca | 2,1 s |
| Kare başına süre, TensorRT FP16, 640 piksel (RTX 3050 Ti) | ortalama 4,3–5,2 ms |

**PG-07 (duyarlılık ≥ %95, yanlış alarm ≤ 1 adet/dk):** yanlış alarm sınırı açık veri setlerinde sağlanıyor; duyarlılık yalnız
64 piksel ve üzerindeki hedeflerde, o da sınırda. Gereksinim henüz karşılanmış sayılmıyor.

Sınırlar:

- 64 piksel sınırı, ilk modelin test sonucu görüldükten sonra eklendi. Son model aynı test kümesindeki karşılaştırmayla seçildi.
- Alarm kuralı doğrulama kümesinde seçildi; test kümesi bu kural için iki kez kullanıldı.
- C270 ile çekilen 173 karede, telefon ekranından gösterilen drone'ların %34,3'ü bulundu; drone içermeyen 103 karenin 17'sinde
  yanlış tespit oldu. Gerçek drone ve kendi kameramızla test ikinci dönemde yapılacak.

| Dosya | İçerik |
| --- | --- |
| `test_v3.txt` | Seçilen modelin bütün test sonuçları (`degerlendir.py` çıktısı) |
| `test_v1.txt` | İlk model, aynı test |
| `alarm_kurali.txt` | Denenen alarm kuralları ve seçilenin test sonucu (`alarm_karar.py` çıktısı) |
| `sure_v3.txt` | Kare başına süre |
| `egitim_v3.csv`, `egitim_v3.png` | Eğitim eğrileri |
| `dogrulama_kesinlik_duyarlilik.png` | Doğrulama kümesinde kesinlik–duyarlılık eğrisi |
