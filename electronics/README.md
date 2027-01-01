# Elektronik

Devre şemaları ve LTspice simülasyonları. Devre henüz kurulmadı; buradaki bütün sonuçlar simülasyondur, ölçüm değildir.

## Klasörler

| Klasör | İçerik | Program |
| --- | --- | --- |
| `kicad/` | İstasyon devre şeması (Şekil 4.6). `Sekil_4_6.kicad_pro` açılır. | KiCad 10 |
| `drawio/` | Elektronik mimari ve bağlantı şeması (Şekil 4.5) | app.diagrams.net |
| `ltspice/` | Tetik hattı, acil stop ve I²C hattı simülasyonları | LTspice 26.2.1 |

Şemalarda 2N2222 kolektörü ile tetik hattı arasında 330 Ω seri direnç vardır. Ara rapordaki şekillerde bu direnç yoktur.

## LTspice dosyaları

`.asc` dosyası açılıp Run'a basılır. `.asy` sembolleri aynı klasörde kalmalıdır; `.plt` dosyaları grafikleri kendiliğinden açar.

| Dosya | Devre |
| --- | --- |
| `A_tetik_hatti_son.asc` | 10 m Cat6 tetik hattı; seri direnç yok / 100 Ω / 330 Ω |
| `A_kotu_durum.asc` | Aynı hat, varsayılan kötü durum (115 Ω kablo, 100 / 20 pF giriş) |
| `A_adim_1n.asc`, `A_adim_0p1n.asc` | Zaman adımı denetimi (100 Ω) |
| `B_acil_stop_son.asc` | Acil stop ve VM izleme; sürücü akımı 0 / 10 mA / 1 A |
| `C_i2c_hatti.asc` | Enkoder I²C hattı; 50–200 pF |

## Başlıca sonuçlar (simülasyon)

| Büyüklük | Sonuç | Sınır |
| --- | --- | --- |
| Tetik hattında en düşük gerilim, dirençsiz | −3,44 V | ≥ −0,3 V |
| Tetik hattında en düşük gerilim, 330 Ω (anma / kötü durum) | +0,24 / +0,20 V | ≥ −0,3 V |
| Acil stopta VM tepe gerilimi | 14,5 V | < 29 V |
| I²C yükselme süresi, 150 / 200 pF | 280 / 373 ns | ≤ 300 ns |
