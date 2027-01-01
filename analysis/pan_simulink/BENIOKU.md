# Pan ekseni Simulink modeli

Gimbalin pan ekseninin modeli. Buradaki bütün sonuçlar simülasyondur, ölçüm değildir; eksen henüz kurulmadı.

Güncel koşu (1 Ocak 2027): yeni yerleşimin ataleti CAD modelindeki J_L = 2,98·10⁻⁴ kg·m² değeriyle hesaplandı. Ara raporda 3,0·10⁻⁴ kullanılmıştı. Model ve `pan_parametreler.m` değişmedi, yeni atalet `pan_analiz.m` içinden verilir.

## Çalıştırma

Gerekenler: MATLAB + Simulink (R2026a ile çalıştırıldı). Ek araç kutusu gerekmiyor.

1. Klasörü MATLAB'da açın ve `kos_hepsi` yazın. Bütün koşular yaklaşık 9 dakika sürer.
2. Şekiller `sekiller/` klasörüne, sayılar `kosu_kaydi.txt` dosyasına yazılır.
3. Model dosyası yoksa `pan_model_olustur` onu yeniden kurar.

## Dosyalar

| Dosya | İçerik |
| --- | --- |
| `pan_ekseni.slx`, `pan_model_olustur.m` | Model ve modeli kuran betik |
| `pan_parametreler.m` | Parametreler. Kayış rijitliği ve sönümü, sürtünme ve piksel gürültüsü varsayımdır, ölçülmedi. |
| `pan_analiz.m` | Modlar, rampa, basamak, süzgeç kazancı, kayış rijitliği taraması |
| `pan_hizlanma.m` | Hızlanma süresi 0,1 / 0,2 s, kilitlenme süresi, hızlı hedef |
| `pan_sacilma.m` | Gürültüden gelen saçılma (20 koşu) |
| `kos_hepsi.m`, `sekil_bicimle.m` | Hepsini çalıştıran betik; şekil biçimi |
| `kosu_kaydi.txt`, `sonuclar_JL298.mat`, `sacilma.mat` | Güncel sonuçlar |
| `matlab.mat` | Ara rapordaki koşunun sonuçları (J_L = 3,0·10⁻⁴) |
| `referans_python/` | Aynı denklemlerin Python karşılığı (ara rapor ataletiyle) |

## Başlıca sonuçlar (simülasyon)

| Büyüklük | Ön tasarım | Yeni yerleşim | Sınır |
| --- | --- | --- | --- |
| Aktarma modu, nominal kayış rijitliği | 23,1 Hz | 62,0 Hz | ≥ 50 Hz |
| Atalet oranı | 71,9 | 9,7 | ≤ 10 |
| 72 °/s rampada kalıcı RMS hata (20 koşu) | 3,2 ± 0,2 piksel | 3,1 ± 0,2 piksel | ≤ 5 piksel |

Aktarma modu gövdenin esnemesini kapsamaz; yapısal modlar `analysis/yapisal_analiz` klasöründedir ve ilki 41,2 Hz'dir.

Kilitlenme süresi (yeni yerleşim, 72 °/s hedef, 10 koşunun ortalaması, sınır < 0,5 s). Kilitlenme, hatanın ±0,5° bandına girip bir daha çıkmadığı an olarak alındı.

| Hızlanma süresi | Kp / Kv (1/s) | Merkezden | Kenardan giriş |
| --- | --- | --- | --- |
| Modeldeki sınırlar | 15 / 60 | 0,30 s | 0,51 s |
| 0,1 s | 15 / 60 | 0,30 s | 0,47 s (hedef görüntüden çıkar) |
| 0,1 s | 15 / 30 | 0,29 s | 0,32 s |
| 0,2 s | 15 / 60 | kilitlenmez | kilitlenmez |
| 0,2 s | 7 / 20 | 0,46 s | 0,44 s |

2°'lik yenilik kapısıyla 120 °/s'den hızlı hedefler duran eksenle zamanında yakalanamıyor: 125 °/s'de 0,61 s, 150 °/s'de izlenemiyor.
