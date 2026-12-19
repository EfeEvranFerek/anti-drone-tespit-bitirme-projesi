# Pan ekseni Simulink modeli (ara rapor Bölüm 4.6)

Gerekenler: MATLAB + Simulink R2021a ya da daha yenisi. Ek araç kutusu gerekmiyor.

1. Klasörü MATLAB'da açın. `pan_model_olustur` modeli kurar, `pan_ekseni.slx` dosyasını yazar ve derleme testini yapar.
2. `S = pan_analiz;` tüm koşuları çalıştırır. Şekiller `sekiller/` klasörüne, özet tablo komut penceresine yazılır.
3. Simulink'in verdiği sayıları `referans_python/` içindeki sonuçlarla karşılaştırın (aynı denklemler, Python/RK4). Gürültü tohumu farklı olduğu için küçük sapmalar normal. Ortalama ya da tepe değerde 2 kattan büyük fark varsa modelde hata vardır.

Parametreler `pan_parametreler.m` dosyasındadır. VARSAYIM olarak işaretlenenler ölçülmeli: kayış sönümü, sürtünme ve piksel gürültüsü.
