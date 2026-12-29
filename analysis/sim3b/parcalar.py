"""BEY-STAR nihai sistem parçaları: ölçü (mm), kütle (g) ve kaynağın güvenilirliği.

kesinlik: "veri"   = satıcı/üretici verisi ya da standart ölçü
          "hesap"  = standarttan hesaplandı (ör. GT2 adım çapı)
          "tahmin" = kaynak bulunamadı, parça gelince ölçülecek
          "tasarım"= bizim 3B baskı parçamız; CAD kesinleşince güncellenecek
"""
import math

GT2_ADIM = 2.0  # mm, diş adımı


def gt2_adim_capi(dis):
    return dis * GT2_ADIM / math.pi


def kayis_eksen_mesafesi(kayis_boyu, d1, d2):
    """Açık kayış boyundan (mm) iki kasnak arası mesafe; ikiye bölme ile çözülür."""
    r1, r2 = d1 / 2, d2 / 2
    fark = r2 - r1

    def boy(c):
        return 2 * math.sqrt(c * c - fark * fark) + math.pi * (r1 + r2) + 2 * fark * math.asin(fark / c)

    alt, ust = fark + 1e-6, kayis_boyu
    for _ in range(100):
        orta = (alt + ust) / 2
        alt, ust = (orta, ust) if boy(orta) < kayis_boyu else (alt, orta)
    return alt


PARCALAR = {
    # --- hareket ---
    "nema17": dict(boyut=(42.3, 42.3, 34.0), mil=(5.0, 24.0), kutle=220,
                   rotor_ataleti_gcm2=34, tutma_torku_Nm=0.28, akim_A=1.3,
                   kesinlik="veri", not_="17HS3401 katalog: 220 g, 34 g·cm², 0,28 N·m"),
    "kasnak20": dict(adim_capi=gt2_adim_capi(20), dis_cap=16.0, boy=16.0, delik=5.0, kutle=8,
                     kesinlik="hesap", not_="adım çapı hesap; flanş çapı/kütle tahmin"),
    "kasnak60": dict(adim_capi=gt2_adim_capi(60), dis_cap=42.0, boy=16.0, delik=8.0, kutle=45,
                     kesinlik="hesap", not_="adım çapı hesap; flanş çapı/kütle tahmin"),
    "kayis200": dict(boy=200.0, genislik=6.0, kalinlik=1.4, kesinlik="veri"),
    "mil8": dict(cap=8.0, boy=150.0, yogunluk=7850, kesinlik="veri",
                 not_="300 mm mil ikiye kesilir; her eksen 150 mm"),
    "rulman608": dict(ic=8.0, dis=22.0, genislik=7.0, kutle=12, kesinlik="veri"),
    "kelepce8": dict(ic=8.0, dis=25.0, genislik=8.0, kutle=9, kesinlik="veri"),
    "tmc2209": dict(boyut=(15.2, 20.3, 12.0), kutle=6, kesinlik="veri",
                    not_="StepStick ölçüsü; yükseklik soğutucuyla tahmin"),
    # --- algılama ---
    "as5600": dict(boyut=(23.0, 23.0, 1.6), miknatis=(6.0, 2.5), hava_araligi=1.5, kutle=3,
                   cozunurluk_bit=12, kesinlik="veri",
                   not_="kart 23×23 mm (satıcı); mıknatıs boyu tahmin; aralık 0,5–3 mm"),
    "b0332": dict(boyut=(38.0, 38.0, 1.6), kutle=18, cozunurluk=(1280, 800), piksel_um=3.0,
                  kesinlik="tahmin", not_="38×38 mm bir satıcıdan, Arducam çiziminden doğrulanmadı"),
    "lens8mm": dict(cap=14.0, boy=22.0, odak=8.0, kutle=20, kesinlik="tahmin",
                    not_="M12 dişli; gövde ölçüsü ve kütle tahmin"),
    # --- kontrol / güç ---
    "nucleo": dict(boyut=(70.0, 82.5, 1.6), kutle=40, kesinlik="veri",
                   not_="NUCLEO-64 kart ölçüsü"),
    "pertinaks": dict(boyut=(70.0, 90.0, 1.6), kutle=15, kesinlik="veri"),
    "adaptor": dict(boyut=(110.0, 50.0, 32.0), kutle=300, kesinlik="tahmin"),
    "acil_stop": dict(mantar_cap=40.0, kutu=(60.0, 60.0, 55.0), kesinlik="veri",
                      not_="mantar 40 mm veri; PETG kutu tasarım"),
    # --- taşıyıcı ---
    "bt160": dict(yukseklik=(970.0, 1600.0), kutle=4100, vida='5/8"', kesinlik="veri",
                  not_="Bosch: 4,1 kg, 97–160 cm; bacak çapı ve açıklığı tahmin"),
}

# --- dinamik model parametreleri (gimbal_takip.py) ---
MOTOR = dict(
    R=2.4, L=2.8e-3,          # faz direnci (Ω) ve endüktansı (H) — 17HS3401 katalog
    kutup_cifti=50,           # 1,8° adım → 50 kutup çifti (200 adım = 50 elektrik turu)
    kt=0.28 / 1.3,            # tork sabiti (N·m/A) ≈ tutma torku / anma akımı; zıt EMK sabiti aynı (V·s/rad)
    detent=0.016,             # en büyük detent torku (N·m), katalog 1,6 N·cm; 4. harmonik
    kesinlik="veri (kt türetildi)",
)
SURUCU = dict(               # MKS TMC2209 V2.0
    besleme=12.0, dusum=1.0,  # 12 V adaptör; diyot + sigorta + MOSFET düşümü ~1 V (tahmin)
    akim_tepe=1.2,            # faz akımı tepe değeri (A); UART ile ayarlanır, anmanın biraz altı (öneri)
    mikroadim=16, interpolasyon=256,  # STEP girişi 1/16, sürücü içinde 1/256'ya yumuşatılır
    kesinlik="veri; akım ayarı önerimiz",
)
ENKODER = dict(              # AS5600 + LUT
    bit=12, gurultu_derece=0.02,           # okuma gürültüsü σ (tahmin, yavaş filtreyle)
    harmonik_derece=(0.25, 0.10),          # mıknatıs kaçıklığından 1. ve 2. harmonik hata (tahmin)
    lut_kalan=0.10,                        # LUT sonrası kalan harmonik payı (tahmin)
    kesinlik="tahmin; parça gelince ölçülecek",
)
KAMERA = dict(               # B0332 + 8 mm
    odak_px=8.0 / 3.0e-3,                  # f / piksel boyu = 2667 px
    tetik_hz=60, pozlama_ms=2.0,
    gecikme_ms=(12.0, 3.0),                # tetik → tespit sonucu dizüstünde: USB aktarım + MJPG çözme + tespit (ort, ±)
    seri_ms=1.0,                           # dizüstü → NUCLEO komut gecikmesi
    kesinlik="tahmin; ölçülecek",
)

# Gimbal kayış düzeni: 200 mm kapalı kayış, 20/60 diş → 1:3
D20 = PARCALAR["kasnak20"]["adim_capi"]
D60 = PARCALAR["kasnak60"]["adim_capi"]
EKSEN_MESAFESI = kayis_eksen_mesafesi(PARCALAR["kayis200"]["boy"], D20, D60)  # ≈ 58,6 mm
ORAN = 60 / 20
ROTOR_YANSIYAN_ATALET = PARCALAR["nema17"]["rotor_ataleti_gcm2"] * 1e-7 * ORAN ** 2  # kg·m²

if __name__ == "__main__":
    print(f"20 diş adım çapı {D20:.3f} mm, 60 diş {D60:.3f} mm")
    print(f"200 mm kayış → eksen mesafesi {EKSEN_MESAFESI:.2f} mm")
    print(f"228 mm kayış → {kayis_eksen_mesafesi(228, D20, D60):.2f} mm")
    print(f"motor ataletinin eksene yansıması: {ROTOR_YANSIYAN_ATALET:.3e} kg·m²")
    for ad, p in PARCALAR.items():
        print(f"{ad:10s} {p['kesinlik']:7s} {p.get('not_', '')}")

# --- kalibrasyon (kurulum) hataları: her kurulumda bir kez oluşan, ölçüm boyunca SABİT kalan hatalar ---
# 1σ değerleri; hepsi tahmin, kalibrasyon yöntemine göre (proje özeti / deney protokolü).
KALIBRASYON = {
    "baz":          dict(sigma=2.0e-3, birim="m", yontem="lazer metre ±1,5 mm + istasyon merkezinin işaretlenmesi"),
    "yukseklik":    dict(sigma=2.0e-3, birim="m", yontem="lazer metre / şerit metre, iki sehpa başı farkı"),
    "yaw":          dict(sigma=0.04, birim="°", yontem="LED'e karşılıklı bakış (enkoder + piksel hatası sınırlar)"),
    "tilt_sifir":   dict(sigma=0.04, birim="°", yontem="LED'e karşılıklı bakış"),
    "egim":         dict(sigma=0.05, birim="°", yontem="pan ekseninin düşeyden sapması (pitch/roll), tüp su terazisi"),
    "eksen_dikligi": dict(sigma=0.05, birim="°", yontem="tilt ekseninin pan'a dikliği; kinematik kalibrasyondan kalan "
                                                     "(kalibre edilmezse baskı toleransıyla 0,2–0,5°)"),
    "odak":         dict(sigma=0.2, birim="%", yontem="satranç tahtası iç kalibrasyonu"),
    "merkez":       dict(sigma=2.0, birim="px", yontem="iç kalibrasyon (cx, cy); bir kısmı karşılıklı bakışta yutulur"),
    "hand_eye":     dict(sigma=0.03, birim="°", yontem="kamera optik ekseninin gimbal eksenlerine göre dönüklüğü (3 eksen)"),
    "enkoder_gecikme": dict(sigma=0.3e-3, birim="s", yontem="tetik ile enkoder okuması arası (I2C); SABİT gecikme, "
                                                           "düzeltilmezse eksen hızıyla çarpılır"),
}

# --- GT2 6 mm kapalı kayış (cam elyaf), 20/60 diş, eksen arası 58,6 mm ---
# Her kol bir yay: F = T0 + k·uzama, 0'ın altına inemez (gevşek kol boşalır).
KAYIS = dict(
    EA=25e3,            # N — eksenel rijitlik (birim uzama başına kuvvet); kaynakta kesin değer yok, tahmin
    EA_aralik=(10e3, 40e3),
    on_gerginlik=15.0,  # N — her koldaki ön gerginlik (tahmin; montajda ayarlanır)
    kayip=0.10,         # kauçuk kayıp faktörü η (50 Hz civarı sönüm için)
    rotor_ataleti=3.6e-6,   # kg·m² — 17HS3401 rotoru 34 g·cm² + 20 diş kasnak ~2 g·cm²
    kesinlik="tahmin; EA ve ön gerginlik ölçülmeli",
)

# --- kamera görüntü modeli (gimbal_takip.py) ---
KAMERA.update(
    tam_kuyu_e=4000,          # tam kuyu kapasitesi (e⁻), foton gürültüsü için (tahmin; OV9281 verisi bulunamadı)
    okuma_gurultusu_dn=2.0,   # okuma gürültüsü σ (8 bit DN, tahmin)
    jpeg_kalite=85,           # MJPG sıkıştırma kalitesi (tahmin; B0332 ayarı ölçülecek)
)
