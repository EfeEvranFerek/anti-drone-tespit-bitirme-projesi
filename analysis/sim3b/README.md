# BEY-STAR nihai sistem simülasyonu (MuJoCo, 3B)

29 Ekim 2026 · Kaşifler talep formundaki (v4) parçalarla kurulmuş iki istasyonlu sistemin fizik tabanlı
simülasyonu: 20 × 10 × 5 m sınıf, 5 m baz, uçan drone, step motorlu gimbal'larla arama ve takip,
üçgenleme, kalibrasyon hataları ve deney protokolündeki başarı ölçütü.

**Sınav cümlesi:** Simülasyon, 5 m bazlı sistemin sınıfta drone'u 4–8 m'de santimetre altı ile 2 cm
arasında bir hatayla bulacağını gösteriyor. Hatanın en büyük kaynakları AS5600 enkoderi ve istasyonun
yönünün (yaw) kalibrasyonu; kayış esnemesi ölçümü bozmuyor.

## Çalıştırma

```
pip install mujoco numpy pillow matplotlib opencv-python "imageio[ffmpeg]"
python dokular.py                         # ilk kurulumda bir kez: doku resimleri
python istasyon.py                        # istasyon.xml
python sinif.py                           # sahne.xml
python calistir_hepsi.py --video          # bütün zincir, ~15 dk (takip senaryoları paralel)
python -m mujoco.viewer --mjcf sahne.xml  # döndürülebilir 3B sahne
```

Tek tek: `python drone_ucus.py izgara --video`, `python gimbal_takip.py izgara --video`,
`python ucgenleme.py`, `python kalibrasyon.py`, `python basari_olcutu.py`.

## Dosyalar

| Dosya | Ne yapar |
| --- | --- |
| `parcalar.py` | Bütün ölçüler, kütleler ve model parametreleri; her biri **veri / hesap / tahmin / tasarım** diye işaretli |
| `istasyon.py` | Tek istasyonun MJCF modeli: BT 160 sehpa, gimbal (pan kulesi, çatal, kayışlar, rulmanlar, AS5600'ler), kamera; arka bacakta kelepçeli elektronik kutusu, acil stop ve sigorta, yerde adaptör; kablolar bacak boyunca |
| `sinif.py` | Sınıf, iki istasyon, öğretmen masası (dizüstü, hub), kablo yolları ve boy kontrolü, drone gövdesi ve pervane aktüatörleri |
| `carpisma_kontrol.py` | Gimbal'ı bütün açılarda döndürüp parçaların çarpışıp çarpışmadığını kontrol eder |
| `drone_ucus.py` | Drone uçuşu: dört pervane itkisi + geometrik uçuş kontrolcüsü; senaryolar `sekiz`, `rastgele`, `uzak`, `izgara` |
| `gimbal_takip.py` | Takip zinciri: kamera (60 Hz tetik, pozlama bulanıklığı, sensör gürültüsü, MJPG) → tespit → dizüstü (alfa-beta, arama) → NUCLEO (1 kHz) → TMC2209 + step motor → GT2 kayış (esnek) → eksen |
| `ucgenleme.py` | Kayıtlardan üçgenleme; hatayı tespit / enkoder kaynaklarına ayırır; hata–mesafe grafiği |
| `kalibrasyon.py` | 10 kurulum hatası (karşılıklı bakış yöntemi modelli), tek tek ve birlikte, 200 kurulum |
| `basari_olcutu.py` | Protokoldeki normalize hata ölçütü, 13 noktalı ızgarada |
| `video_sunum.py` | Sunum videosu (`kayitlar/sunum_<senaryo>.mp4`, 1920×1080): önce kamera istasyonları gezer, sonra takip — genel görünüm + bakış ışınları, iki kameranın gözü, canlı konum ve hata. Kayıtlardan yeniden oynatır |
| `video_calisma.py` | Çalışma kaydı videosu (`kayitlar/calisma_uzak.mp4`): elde tutulan kamera gibi tek çekim, dizüstü ekranında canlı izleme arayüzü, ekran kaydı |
| `video_tanitim.py` | Tanıtım videosu (`kayitlar/tanitim.mp4`, ~93 s): açılış, 11 duraklı parça turu (parlatma, röntgen, oklu etiketler, form kalem no), çalışırken canlı etiketler, dizüstü ekranı, kapanış kartı |
| `calistir_hepsi.py` | Hepsini sırayla çalıştırır |
| `goruntu_al.py` | `goruntuler/` klasörünü baştan üretir: sistem (genel, arkadan, masa), istasyon (uzak, arkadan), gimbal (ön, arka, yan), pan kayışı ve enkoder, kamera, elektronik (bacak, kutu), acil stop, güç (adaptör, sigorta), bilgisayar, drone, iki kameranın gözü |
| `kayitlar/` | Üç grafik ve `*_ozet.txt` sonuçları. CSV/NPZ kayıtları ve videolar büyük olduğu için depoda yok; betikler yeniden üretir |

## Sonuçlar (son çalıştırma)

Tohumlar sabit, ama görüntüleme paralel süreçlerde bit bit aynı çıkmıyor; çalıştırmadan çalıştırmaya
konum hataları ±0,2 mm, başarı ölçütü oranı birkaç puan oynuyor.

**Takip** (kilitlendikten 1 s sonra; dört senaryo): iki istasyon da 0,27 s'de buluyor, karelerin %100'ünde
drone görüntüde. Merkezden sapma RMS 2,5–5,0 px (görüş alanı ±640 × ±400 px). Motor en çok 35° elektrik
geride (adım kaçırma 180°'de), mil torku en çok 143 / 258 mN·m.

**Konum hatası** (3B RMS):

| | Kalibrasyon kusursuz | Kalibrasyonla (ortanca kurulum) |
| --- | --- | --- |
| Uçuşlar, 3,8–8,4 m (~12.800 kare) | 10,6 mm | 13,7 mm (kurulumların %90'ı < 19,4 mm) |
| 8 m'de (uçuş, `uzak` + `izgara`) | ~16 mm | — |
| Monte Carlo 4 / 6 / 8 m (tespit hariç) | 5,4 / 9,3 / 14,6 mm | 8,7 / 14,3 / 22,1 mm |

Kaynaklara ayrılınca (uçuş, kalibrasyon kusursuz): yalnız tespit 5–7 mm, yalnız enkoder 7–10 mm.

**Kalibrasyon hatalarının tek başına etkisi, 8 m:** yaw (karşılıklı bakış, 0,04°) 13,5 mm · eğim (0,05°)
6,5 mm · tilt sıfırı 4,2 mm · baz (2 mm) 3,5 mm · eksen dikliği 2,2 mm · yükseklik 1,0 mm · merkez,
hand–eye, odak, enkoder gecikmesi ≤ 0,2 mm (karşılıklı bakış bunları yutuyor).

**Başarı ölçütü (13 noktalı ızgara):** noktaların ortalama hatasının RMS'i 6,8 mm (kalibrasyon kusursuz),
12,8 mm (ortanca kurulum). Model σᵢ ile normalize edilince RMS(nᵢ) ortancası 0,59–0,65 (%10–90:
~0,4–1,0); bant 0,64–1,28, |nᵢ| > 3 hiç yok; ölçüt kurulumların %39–47'sinde "geçti" (iki çalıştırma).
Yani bağımsız hata modeli, simülasyonun gerçek hatasını yaklaşık **1,5–1,7 kat fazla** tahmin ediyor. Muhtemel neden: simülasyonda
enkoder hatasının tek bir rastgele hali var (harmonik fazları sabit), model ise bütün hallerin ortalamasını
alıyor. Ölçüt, modeli bu kadar yanlış tahmin ettiğini yakalayabiliyor, yani tasarlandığı gibi çalışıyor.

**Kayış:** pan'da motor/3 ile eksen açısı arasındaki fark RMS 0,007–0,013°, en çok 0,08° (3,8 px). Enkoder
çıkış milinde olduğu için bu fark ölçüme girmiyor; motor milinde olsaydı girerdi.

**Güncel gövdeyle (1 Ocak 2027, `kayitlar/guncel_govde/`):** yukarıdaki sonuçlar ön tasarımın gövdesiyledir. Yalnız eksen
ataletleri güncel gövdeninkine (pan 2,98·10⁻⁴, tilt 2,11·10⁻⁵ kg·m²) indirilince: konum hatası 10,5 mm (önce 10,6), 200 kurulumun
ortancası 13,6 mm (önce 13,7); ilk tespitten 0,5 s sonrasından itibaren merkezden sapma 2,3–4,5 px (önce 2,5–5,0); mil torku en çok
72 mN·m (önce 143). Yeniden üretmek için ortam değişkeni `BEYSTAR_GOVDE=guncel` ile `gimbal_takip.py sekiz rastgele uzak izgara`, sonra
`ucgenleme.py` ve `kalibrasyon.py`. Dizüstünde Intel ekran kartı seçilirse yaklaşık 25 kat yavaştır; NVIDIA kartı seçilmelidir.

## Simülasyonun bulduğu tasarım ve yazılım sonuçları

1. **Pan rezonansı (~32 Hz).** Tilt motoru pan ekseninden 90 mm uzakta: motora yansıyan yük ataleti
   rotorun ~90 katı (önerilen < 10). Gimbal CAD'inde tilt motorunu pan eksenine yaklaştırmak ataleti
   2–3 kat düşürür.
2. **NUCLEO yazılımı:** hızlı döngü motora verilen **adım konumunu** izlemeli; enkoder yalnızca yavaş bir
   düzeltme (~0,2 s süzgeç) olarak girmeli. Enkoderi doğrudan hızlı döngüye koymak rezonansı büyütüp adım
   kaçırttı.
3. **Enkoder kilidi pozlamanın ortasında** alınmalı (tetik + pozlama/2). Sabit gecikme düzeltilmezse eksen
   hızıyla çarpılıp hata olur.
4. **Tespit:** sabit eşik yerine yerel arka plana göre eşik (arka planın %75'inden koyu): yarı saydam
   pervaneler ağırlık merkezini kaydırmıyor; hata 3,0 → 1,4 px. Görüntü kenarına değen (kesik) tespitler
   üçgenlemeye alınmamalı.
5. **Kalibrasyon:** eğim için tüp su terazisi (yuvarlak terazi ~0,2° → 8 m'de 25 mm). Karşılıklı bakışta
   çok karenin ortalaması (yaw 0,04° → 0,01° olursa 8 m'de 13,5 → 3,4 mm). Eksen dikliği kalibre edilmeli
   (edilmezse ~0,3° → 13 mm).
6. **Kablo:** NUCLEO için formdaki 3 m USB yetmiyor (3,7–4,5 m gerekli) → 5 m kablo. Kamera USB'si
   (~1 m + 5 m uzatma) ve 10 m Cat6 yetiyor.
7. **Kayış ön gerginliği ~15 N.** Daha gevşek kayış ölçümü bozmuyor, ama kol boşalmaya (boşluk) başlıyor
   (4 N'da zamanın %4'ü).

## Modelde olmayanlar / kısıtlar

- **Lens bozulması** yok (MuJoCo iğne deliği kamera çizer); iç kalibrasyondan kalan hata ~0,1 px varsayılıyor.
- **Gövde ve sehpa esnemesi** dinamikte yok. El hesabı: pan kulesi eğilmesi 0,003° (0,16 px). Sehpanın
  dönmeye karşı kayması (protokoldeki 20 dönüş testi) yok.
- **Tespit** sade bir koyu leke ağırlık merkezi; gerçek sınıfta insanlar, ışık değişimi, gölge ve karmaşık
  arka plan yok. Gerçek dedektör (ör. öğrenen model) farklı sapmalar verebilir.
- **Zamanlama:** dizüstü gecikmesi düzgün dağılım (12 ± 3 ms); USB kare düşmesi ve işletim sistemi
  takılmaları yok. İki kamera kusursuz eşzamanlı (Cat6 + 2N2222 gecikmesi ns mertebesi, ihmal).
- **Step motor:** iki fazlı ideal model + detent; TMC2209'un StealthChop davranışı, ısınma ve gerçek sönüm
  yok (sönüm tahmin, ring-down testiyle ölçülmeli).
- **Drone:** basit aerodinamik (sürükleme), yer etkisi ve pervane rüzgarı yok; parlak/koyu renk varsayımı
  mono kamerada aydınlatmaya bağlı.
- **Kablo sürüklemesi** (gimbal'a kablo torku) yok.
- 8 m değerleri uçuşta 13 nokta ve `uzak` senaryosunda var; 8 m üstü yalnız Monte Carlo.

## Parçalar gelince ölçülecekler (simülasyondaki tahminlerin yerine)

| Ne | Simülasyonda | Nasıl ölçülür |
| --- | --- | --- |
| AS5600 ham hata eğrisi ve LUT sonrası kalan | 0,25° / 0,10° harmonik, %10 kalan, σ 0,02° | Referans açıyla (ör. 8 mm lensle uzak hedef) tam tur LUT |
| Pan sönümü / rezonans | sönüm 0,002 + rotor 0,001 N·m·s/rad, kayış η 0,1 | Ring-down: eksene vur, salınımın sönüşünü kaydet |
| Kayış EA, ön gerginlik | 25 kN (10–40), 15 N | Kayış titreşim frekansı (gerginlik ölçer uygulaması) |
| Tetik → pozlama gecikmesi, tam kuyu, okuma gürültüsü, MJPG kalitesi | 0 / 4000 e⁻ / 2 DN / 85 | Osiloskop + LED; karanlık ve düz alan kareleri |
| Görüntü → dizüstü gecikmesi | 12 ± 3 ms | Tetik anı damgası ile tespit anı farkı |
| Karşılıklı bakış yaw hatası | 0,04° | Aynı bakışı 20 kez tekrarla, dağılım |
| Tespit sapması (gerçek drone / balon) | 0,9 px (asılı), 1,1 px (hareketli) | Bilinen noktada asılı hedef, iki istasyon |
