"""Nihai sistemin sınıf sahnesi: 20×10×5 m boş sınıf, iki istasyon (5 m baz), dizüstü, kablolar, drone.

Koordinatlar (m): sınıfın ortası (0,0,0); x boyu 20 m (−10…+10), y eni 10 m (−5…+5), tavan 5 m.
İstasyonlar −x ucunda, +x yönüne (sınıfın uzak duvarına) bakar.

Çalıştırma:  python sinif.py     -> sahne.xml yazar, kablo boylarını ve kameraların açısını basar
             python -m mujoco.viewer --mjcf sahne.xml
"""
import math
import os
from pathlib import Path

from istasyon import istasyon, sahne, SEHPA_H, TILT_YUKSEKLIK

KLASOR = Path(__file__).parent

# --- yerleşim (m) ---
SINIF = (20.0, 10.0, 5.0)
BAZ = 5.0
IST_X = -8.0
ISTASYONLAR = {"ist1": (IST_X, -BAZ / 2), "ist2": (IST_X, +BAZ / 2)}
MASA = (-9.3, 0.0)          # öğretmen masası, istasyonların arkasında
DRONE_BASLANGIC = (-2.8, 0.0, 2.2)   # bazın ortasından 5,2 m; uçuş alanının merkezi

# kablo bütçesi (m): formdaki boylar
KABLO_BUTCESI = {"kamera_usb": 1.0 + 5.0,   # kameranın kendi kablosu (~1 m, tahmin) + 5 m aktif uzatma
                 "nucleo_usb": 5.0, "cat6": 10.0}  # NUCLEO: formdaki 3 m yetmedi, 5 m yeni kablo alınacak


def f(*v):
    return " ".join(f"{x:.5g}" for x in v)


DOKU = (Path(__file__).parent / "dokular").as_posix()
SINIF_MALZEME = f"""
    <texture name="t_duvar" type="2d" file="{DOKU}/duvar.png"/>
    <texture name="t_ahsap" type="2d" file="{DOKU}/ahsap.png"/>
    <material name="m_duvar" texture="t_duvar" texuniform="true" texrepeat="0.5 0.5" specular="0.05" shininess="0.05"/>
    <material name="m_ahsap" texture="t_ahsap" texuniform="true" texrepeat="1.6 1.6" specular="0.25" shininess="0.3"/>
    <material name="m_tahta" specular="0.6" shininess="0.7" reflectance="0.05"/>
    <material name="m_metal" specular="0.6" shininess="0.6" reflectance="0.03"/>
    <material name="lamba" emission="1"/><material name="pencere" emission="0.4"/><material name="ekran" emission="0.6"/>"""


def kutu(ad, merkez, boyut, rgba, **kw):
    ek = " ".join(f'{k}="{v}"' for k, v in kw.items())
    return f'<geom name="{ad}" type="box" pos="{f(*merkez)}" size="{f(*(b / 2 for b in boyut))}" rgba="{rgba}" {ek}/>'


def site(ad, pos):
    return f'<site name="{ad}" pos="{f(*pos)}" size="0.004" rgba="1 1 0 0"/>'


def sinif_odasi():
    L, W, Hs = SINIF
    t = 0.1
    # group 3: dışarıdan bakarken gizlenen duvarlar/tavan (kameraların gözünde görünür)
    g = ['<geom name="zemin" type="plane" size="10 5 0.1" material="zemin"/>']
    duvar = "0.86 0.85 0.80 1"
    g.append(kutu("duvar_uzak", (L / 2 + t / 2, 0, Hs / 2), (t, W, Hs), duvar, material="m_duvar"))
    g.append(kutu("duvar_yakin", (-L / 2 - t / 2, 0, Hs / 2), (t, W, Hs), duvar, group="3", material="m_duvar"))
    g.append(kutu("duvar_sol", (0, W / 2 + t / 2, Hs / 2), (L, t, Hs), duvar, material="m_duvar"))
    g.append(kutu("duvar_sag", (0, -W / 2 - t / 2, Hs / 2), (L, t, Hs), duvar, group="3", material="m_duvar"))
    g.append(kutu("tavan", (0, 0, Hs + t / 2), (L, W, t), "0.93 0.93 0.92 1", group="3", material="m_duvar"))
    # uzak duvarda yazı tahtası (kameraların arka planı)
    g.append(kutu("tahta", (L / 2 - 0.02, 0, 1.75), (0.03, 4.0, 1.2), "0.97 0.97 0.97 1", material="m_tahta"))
    g.append(kutu("tahta_cerceve", (L / 2 - 0.01, 0, 1.75), (0.02, 4.1, 1.3), "0.55 0.55 0.58 1", material="m_metal"))
    # sol duvarda pencereler
    for n, x in enumerate((-6, -2, 2, 6)):
        g.append(kutu(f"pencere{n}", (x, W / 2 - 0.02, 2.2), (2.4, 0.03, 1.6), "0.70 0.82 0.95 1",
                      material="pencere"))
    # tavan lambaları (görsel) + ışık kaynakları
    isik = []
    for i, x in enumerate((-7.5, -2.5, 2.5, 7.5)):
        for j, y in enumerate((-2.5, 2.5)):
            g.append(kutu(f"lamba{i}{j}", (x, y, Hs - 0.02), (1.2, 0.3, 0.03), "1 1 0.97 1", material="lamba"))
            isik.append(f'<light pos="{f(x, y, Hs - 0.1)}" dir="0 0 -1" diffuse="0.16 0.16 0.155" '
                        f'specular="0.05 0.05 0.05" castshadow="{"true" if (i, j) in ((1, 0), (1, 1)) else "false"}" '
                        f'cutoff="80" exponent="1" attenuation="1 0 0"/>')
    return "\n    ".join(isik + g)


def masa(ad, xy, boyut, rgba, h=0.75):
    x, y = xy; d, w = boyut
    g = [kutu(f"{ad}_ust", (x, y, h - 0.015), (d, w, 0.03), rgba, material="m_ahsap")]
    for sx in (-1, 1):
        for sy in (-1, 1):
            g.append(f'<geom name="{ad}_ayak{sx}{sy}" type="cylinder" '
                     f'fromto="{f(x + sx * (d / 2 - 0.04), y + sy * (w / 2 - 0.04), 0, x + sx * (d / 2 - 0.04), y + sy * (w / 2 - 0.04), h - 0.03)}" '
                     f'size="0.015" rgba="0.3 0.3 0.32 1" material="m_metal"/>')
    return g


def ogretmen_masasi():
    x, y = MASA; h = 0.75
    g = masa("masa", MASA, (0.7, 1.4), "0.55 0.45 0.35 1")
    # dizüstü (15,6", ölçü tahmin: 360×255×22 mm, ~2,2 kg) — ekran 105° açık
    g.append(kutu("dizustu_govde", (x, y, h + 0.011), (0.255, 0.36, 0.022), "0.22 0.22 0.25 1", material="m_metal"))
    g.append(kutu("dizustu_klavye", (x + 0.02, y, h + 0.0225), (0.12, 0.30, 0.001), "0.05 0.05 0.05 1"))
    ax, az = x - 0.1275, h + 0.022
    aci = math.radians(15)  # dikeyden geriye
    ex, ez = ax - 0.12 * math.sin(aci), az + 0.12 * math.cos(aci)
    g.append(f'<geom name="dizustu_ekran" type="box" pos="{f(ex, y, ez)}" size="0.0035 0.18 0.12" '
             f'euler="0 {-15} 0" rgba="0.15 0.15 0.17 1"/>')
    g.append(f'<geom name="dizustu_panel" type="box" pos="{f(ex + 0.004 * math.cos(aci), y, ez + 0.004 * math.sin(aci))}" '
             f'size="0.0005 0.17 0.105" euler="0 {-15} 0" rgba="0.10 0.25 0.45 1" material="ekran"/>')
    # UGREEN USB 3.0 hub (ölçü tahmin 100×30×15 mm)
    g.append(kutu("hub", (x + 0.05, y + 0.32, h + 0.0075), (0.03, 0.10, 0.015), "0.6 0.6 0.62 1"))
    s = [site("s_dizustu_sol", (x, y - 0.18, h + 0.011)), site("s_dizustu_sag", (x, y + 0.18, h + 0.011)),
         site("s_hub", (x + 0.05, y + 0.37, h + 0.0075)), site("s_hub_dizustu", (x + 0.05, y + 0.27, h + 0.0075))]
    return "\n    ".join(g + s)


def drone(pos):
    """Genel 5" quadcopter: 250 mm dingil mesafesi, X gövde, ~430 g. Serbest gövde (6 serbestlik)."""
    kol = 0.250 / 2 / math.sqrt(2)  # motor merkezinin x/y uzaklığı
    g = [kutu("drone_plaka", (0, 0, 0), (0.09, 0.09, 0.004), "0.08 0.08 0.08 1", mass="0.040"),
         kutu("drone_batarya", (0, 0, 0.022), (0.075, 0.035, 0.030), "0.85 0.55 0.10 1", mass="0.180"),
         kutu("drone_fc", (0, 0, -0.012), (0.035, 0.035, 0.018), "0.15 0.35 0.15 1", mass="0.020"),
         kutu("drone_kamera", (0.05, 0, -0.008), (0.015, 0.02, 0.02), "0.1 0.1 0.1 1", mass="0.010")]
    for n, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, -1), (-1, 1))):
        mx, my = sx * kol, sy * kol
        g.append(f'<geom name="drone_kol{n}" type="capsule" fromto="0 0 0 {f(mx, my)} 0" size="0.007" '
                 f'rgba="0.08 0.08 0.08 1" mass="0.010"/>')
        g.append(f'<geom name="drone_motor{n}" type="cylinder" fromto="{f(mx, my, 0, mx, my, 0.018)}" '
                 f'size="0.0115" rgba="0.6 0.6 0.65 1" mass="0.030"/>')
        g.append(f'<geom name="drone_pervane{n}" type="cylinder" fromto="{f(mx, my, 0.022, mx, my, 0.024)}" '
                 f'size="0.0635" rgba="0.2 0.2 0.25 0.28" mass="0.004"/>')
        # iki kanat (görsel; videoda döndürülür), dönen diskin içinde
        for h in "ab":
            g.append(f'<geom name="drone_kanat{n}{h}" type="box" pos="{f(mx, my, 0.0232)}" size="0.062 0.0055 0.0008" '
                     f'euler="0 0 {0 if h == "a" else 90}" rgba="0.12 0.12 0.14 0.9" mass="0.0005" '
                     f'contype="0" conaffinity="0"/>')
        g.append(f'<site name="drone_itki{n}" pos="{f(mx, my, 0.023)}" size="0.004"/>')
    return f"""<body name="drone" pos="{f(*pos)}">
      <freejoint name="drone"/>
      <site name="drone_merkez" pos="0 0 0" size="0.005" rgba="1 0 0 0"/>
      {"".join(g)}
    </body>"""


# Pervane modeli (5" pervane + 2306 sınıfı motor, tahmin): itki 0–4 N, tork/itki oranı 0,016 m,
# motor + ESC gecikmesi 1. derece 25 ms. Dönüş yönleri çaprazlar aynı: 0,2 → +1; 1,3 → −1.
PERVANE = dict(itki_max=4.0, tork_orani=0.016, gecikme=0.025, yon=(+1, -1, +1, -1))


def drone_aktuatorleri():
    p = PERVANE
    return "".join(
        f'<general name="drone_rotor{n}" site="drone_itki{n}" gear="0 0 1 0 0 {s * p["tork_orani"]}" '
        f'dyntype="filter" dynprm="{p["gecikme"]}" ctrlrange="0 {p["itki_max"]}" ctrllimited="true"/>'
        for n, s in enumerate(p["yon"]))


def kablo_yollari():
    """İstasyonlar arası ve istasyon–masa kabloları. Her biri yerde yürüyen düz parçalar."""
    s, t = [], []
    mx, my = MASA
    for ad, (x, y) in ISTASYONLAR.items():
        k = 1 if y > 0 else -1
        # kamera USB'si: istasyonun yer noktasından masa ayağına, oradan dizüstünün yanına
        # masaya ayağın dışından çıkar (ayaklar ±0,31 / ±0,66), üst kenardan dizüstüne
        s.append(site(f"{ad}_yer_masa", (mx + 0.38, my + k * 0.58, 0.003)))
        s.append(site(f"{ad}_masa_kenar", (mx + 0.38, my + k * 0.58, 0.762)))
        s.append(site(f"{ad}_duvar_priz", (-SINIF[0] / 2 + 0.02, y, 0.30)))
        s.append(site(f"{ad}_duvar_dip", (-SINIF[0] / 2 + 0.03, y, 0.004)))
        t.append(f'<spatial name="{ad}_kamera_uzatma" width="0.0035" rgba="0.1 0.1 0.1 1">'
                 f'<site site="{ad}_s_usb_yer"/><site site="{ad}_yer_masa"/><site site="{ad}_masa_kenar"/>'
                 f'<site site="s_dizustu_{"sag" if k > 0 else "sol"}"/></spatial>')
        # hub dizüstünün +y yanında: −y'deki istasyonun kablosu dizüstünün önünden (masa üstünde) dolaşır
        on_ = (f'<site site="{ad}_masa_on1"/><site site="{ad}_masa_on2"/>' if k < 0 else "")
        if k < 0:
            s.append(site(f"{ad}_masa_on1", (mx + 0.19, my - 0.30, 0.753)))
            s.append(site(f"{ad}_masa_on2", (mx + 0.19, my + 0.42, 0.753)))
        t.append(f'<spatial name="{ad}_nucleo_usb_masa" width="0.003" rgba="0.25 0.25 0.25 1">'
                 f'<site site="{ad}_s_usb_yer"/><site site="{ad}_yer_masa"/><site site="{ad}_masa_kenar"/>'
                 f'{on_}<site site="s_hub"/></spatial>')
        t.append(f'<spatial name="{ad}_sebeke" width="0.004" rgba="0.9 0.9 0.9 1">'
                 f'<site site="{ad}_duvar_priz"/><site site="{ad}_duvar_dip"/><site site="{ad}_s_adaptor_sebeke"/>'
                 f'</spatial>')
    t.append('<spatial name="hub_dizustu" width="0.003" rgba="0.25 0.25 0.25 1">'
             '<site site="s_hub"/><site site="s_hub_dizustu"/></spatial>')
    # tetik: ist1 NUCLEO (ana) → kendi kamerası (kısa) ve Cat6 ile ist2 kamerası
    s.append(site("cat6_yer1", (IST_X - 0.6, -BAZ / 2 + 0.3, 0.003)))
    s.append(site("cat6_yer2", (IST_X - 0.6, +BAZ / 2 - 0.3, 0.003)))
    t.append('<spatial name="tetik_cat6" width="0.003" rgba="0.15 0.45 0.85 1">'
             '<site site="ist1_s_ekutu_alt"/><site site="ist1_s_bacak_kutu_alt"/><site site="ist1_s_bacak_dip"/>'
             '<site site="cat6_yer1"/><site site="cat6_yer2"/>'
             '<site site="ist2_s_usb_yer"/><site site="ist2_s_bacak_dip"/><site site="ist2_s_bacak_ust"/>'
             '<site site="ist2_s_taban_alt"/><site site="ist2_s_taban_kenar"/><site site="ist2_s_catal"/>'
             '<site site="ist2_s_catal_arka"/><site site="ist2_s_catal_ust"/><site site="ist2_s_kamera"/></spatial>')
    t.append('<spatial name="tetik_ist1" width="0.0015" rgba="0.15 0.45 0.85 1">'
             '<site site="ist1_s_ekutu_ust"/><site site="ist1_s_bacak_kutu"/><site site="ist1_s_bacak_ust"/>'
             '<site site="ist1_s_taban_alt"/><site site="ist1_s_taban_kenar"/><site site="ist1_s_catal"/>'
             '<site site="ist1_s_catal_arka"/><site site="ist1_s_catal_ust"/>'
             '<site site="ist1_s_kamera"/></spatial>')
    return "\n    ".join(s), "".join(t)


def nisan(ist_xy, hedef):
    """İstasyonun kamerasını hedefe çeviren pan/tilt (derece). Tilt + = burun aşağı (y ekseni)."""
    zc = (SEHPA_H + TILT_YUKSEKLIK) / 1000
    dx, dy, dz = hedef[0] - ist_xy[0], hedef[1] - ist_xy[1], hedef[2] - zc
    return math.degrees(math.atan2(dy, dx)), -math.degrees(math.atan2(dz, math.hypot(dx, dy)))


def kur():
    ist = [istasyon(ad, x, y) for ad, (x, y) in ISTASYONLAR.items()]
    kablo_site, kablo_tendon = kablo_yollari()
    dunya = "\n    ".join([sinif_odasi(), ogretmen_masasi(), kablo_site, drone(DRONE_BASLANGIC)])
    xml = sahne(ist, dunya=dunya, ek_tendon=kablo_tendon, ek_aktuator=drone_aktuatorleri())
    xml = xml.replace("</asset>", SINIF_MALZEME + "\n  </asset>", 1)
    # paralel süreçler aynı dosyayı okur: içerik değiştiyse geçici dosyaya yazıp atomik olarak değiştir
    hedef = KLASOR / "sahne.xml"
    if not hedef.exists() or hedef.read_text(encoding="utf-8") != xml:
        gecici = hedef.with_suffix(f".{os.getpid()}.tmp")
        gecici.write_text(xml, encoding="utf-8")
        os.replace(gecici, hedef)
    return xml


if __name__ == "__main__":
    import mujoco
    kur()
    model = mujoco.MjModel.from_xml_path(str(KLASOR / "sahne.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    def boy(*adlar):
        return sum(data.ten_length[model.tendon(a).id] for a in adlar)

    print("Kablo boyları (düz çizgi; sarkma ve kıvrım payı yok):")
    for ad in ISTASYONLAR:
        kam = boy(f"{ad}_k_usb_kamera", f"{ad}_kamera_uzatma")
        nuc = boy(f"{ad}_k_usb_nucleo", f"{ad}_nucleo_usb_masa")
        print(f"  {ad} kamera USB {kam:4.2f} m / bütçe {KABLO_BUTCESI['kamera_usb']} m   "
              f"NUCLEO USB {nuc:4.2f} m / bütçe {KABLO_BUTCESI['nucleo_usb']} m")
    print(f"  Cat6 tetik {boy('tetik_cat6'):4.2f} m / bütçe {KABLO_BUTCESI['cat6']} m")
    for ad, xy in ISTASYONLAR.items():
        p, t = nisan(xy, DRONE_BASLANGIC)
        uz = math.dist((*xy, (SEHPA_H + TILT_YUKSEKLIK) / 1000), DRONE_BASLANGIC)
        print(f"  {ad}: drone'a {uz:.2f} m, pan {p:+.1f}°, tilt {t:+.1f}°")
    print(f"drone kütlesi {model.body_subtreemass[model.body('drone').id] * 1000:.0f} g")
