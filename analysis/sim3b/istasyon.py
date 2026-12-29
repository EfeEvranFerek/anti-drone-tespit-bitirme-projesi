"""Bir BEY-STAR istasyonunun MuJoCo modeli (MJCF): sehpa + gimbal + kamera + elektronik.

Bütün ölçüler parcalar.py'den gelir (mm), MJCF'e metre olarak yazılır.
Koordinatlar: istasyon tabanı yerde (0,0,0); x = kameranın sıfır açıda baktığı yön, z = yukarı.

Çalıştırma:  python istasyon.py          -> istasyon.xml yazar
             python -m mujoco.viewer --mjcf istasyon.xml   -> döndürülebilir 3B pencere
"""
import math

import numpy as np
from pathlib import Path

from parcalar import PARCALAR as P, D20, D60, EKSEN_MESAFESI, KAYIS as P_KAYIS

KLASOR = Path(__file__).parent

# --- yerleşim kararları (mm); gimbal CAD'i olmadığı için bunlar önerimiz ---
SEHPA_H = 1300.0           # sehpa başlığı üst yüzü (BT 160: 970–1600)
AYAK_YARICAPI = 550.0      # ayakların yere bastığı çember (tahmin)
AYAK_CAPI = 25.0           # alüminyum bacak (tahmin)
TABAN_KALINLIK = 15.0      # sehpa adaptörü + gimbal tabanı (PETG-CF)
TILT_YUKSEKLIK = 175.0     # tilt ekseni, sehpa başlığının üstünde
KOL_IC = 30.0              # çatal kollarının iç yüzü (± y)
KOL_KALINLIK = 12.0

RENK = {
    "petg": "0.42 0.44 0.48 1", "petgcf": "0.26 0.27 0.30 1", "al": "0.78 0.79 0.80 1",
    "celik": "0.86 0.87 0.89 1", "motor": "0.05 0.05 0.05 1", "kayis": "0.03 0.03 0.03 1",
    "miknatis": "0.55 0.55 0.6 1", "as5600": "0.35 0.15 0.55 1", "kamera": "0.05 0.25 0.12 1",
    "lens": "0.02 0.02 0.02 1", "nucleo": "0.93 0.93 0.90 1", "pertinaks": "0.15 0.45 0.20 1",
    "tmc": "0.75 0.10 0.10 1", "kutu": "0.85 0.85 0.88 0.25", "sehpa": "0.70 0.72 0.75 1",
    "kirmizi": "0.85 0.05 0.05 1", "sari": "0.95 0.80 0.05 1",
}


# renk sınıfı → malzeme (parlaklık, yansıma, doku); renk yine geom'un rgba'sından gelir
MALZEME = {"al": "m_al", "sehpa": "m_al", "celik": "m_celik", "miknatis": "m_celik", "petgcf": "m_karbon",
           "petg": "m_petg", "kutu": "m_petg", "motor": "m_koyu", "kayis": "m_mat", "lens": "m_cam",
           "kamera": "m_pcb", "nucleo": "m_pcb", "pertinaks": "m_pcb", "tmc": "m_pcb", "as5600": "m_pcb",
           "kirmizi": "m_petg", "sari": "m_petg"}
DOKU = (Path(__file__).parent / "dokular").as_posix()
MALZEME_XML = f"""
    <texture name="t_karbon" type="2d" file="{DOKU}/karbon.png"/>
    <texture name="t_firca" type="2d" file="{DOKU}/firca.png"/>
    <material name="m_al" texture="t_firca" texuniform="true" texrepeat="12 12" specular="0.6" shininess="0.55" reflectance="0.04"/>
    <material name="m_celik" specular="0.9" shininess="0.85" reflectance="0.08"/>
    <material name="m_karbon" texture="t_karbon" texuniform="true" texrepeat="90 90" specular="0.3" shininess="0.35"/>
    <material name="m_petg" specular="0.15" shininess="0.2"/>
    <material name="m_koyu" specular="0.45" shininess="0.5"/>
    <material name="m_mat" specular="0.05" shininess="0.05"/>
    <material name="m_cam" specular="1" shininess="0.95" reflectance="0.15"/>
    <material name="m_pcb" specular="0.35" shininess="0.45"/>"""


def m(*mm):
    """mm değer(ler)ini MJCF metre metnine çevirir."""
    return " ".join(f"{v / 1000:.5g}" for v in mm)


def geom(ad, tip, renk, kutle=None, **kw):
    if renk in MALZEME and "material" not in kw:
        kw["material"] = MALZEME[renk]
    ozel = " ".join(f'{k}="{v}"' for k, v in kw.items())
    k = f' mass="{kutle / 1000:.5g}"' if kutle is not None else ""
    return f'<geom name="{ad}" type="{tip}" rgba="{RENK[renk]}"{k} {ozel}/>'


def kutu(ad, merkez, boyut, renk, kutle=None, **kw):
    return geom(ad, "box", renk, kutle, pos=m(*merkez), size=m(*(b / 2 for b in boyut)), **kw)


def silindir(ad, a, b, r, renk, kutle=None, **kw):
    return geom(ad, "cylinder", renk, kutle, fromto=m(*a, *b), size=m(r), **kw)


def nema17(on, merkez, eksen):
    """NEMA 17: siyah gövde + iki gümüş kapak + mil. eksen: mil yönü ('+z', '-y' ...)."""
    a, b, c = P["nema17"]["boyut"]
    mil_cap, mil_boy = P["nema17"]["mil"]
    i = "xyz".index(eksen[1]); s = 1 if eksen[0] == "+" else -1

    def nok(t):  # eksen boyunca t (mm) ötedeki nokta
        p = list(merkez); p[i] += s * t; return p

    def boyut(uz):
        d = [a, b, a]; d[i] = uz; return d

    g = [kutu(f"{on}_govde", merkez, boyut(c - 8), "motor", P["nema17"]["kutle"] - 40),
         kutu(f"{on}_kapak1", nok(c / 2 - 2), boyut(4), "al", 20),
         kutu(f"{on}_kapak2", nok(-c / 2 + 2), boyut(4), "al", 20),
         silindir(f"{on}_flans", nok(c / 2), nok(c / 2 + 2), 11, "al", 2),
         silindir(f"{on}_mil", nok(c / 2), nok(c / 2 + mil_boy), mil_cap / 2, "celik", 3)]
    return g, nok(c / 2)  # yüz merkezi


def kasnak(on, merkez, eksen, dis, gobek=-1):
    """GT2 kasnak: göbek + dişli kısım + iki flanş. merkez: dişli ortası; gobek: göbeğin yönü (±1)."""
    p = P[f"kasnak{dis}"]
    i = "xyz".index(eksen); r = p["adim_capi"] / 2

    def nok(t):
        q = list(merkez); q[i] += t; return q

    # dönüş görünsün diye flanş yüzünde koyu bir işaret çizgisi (göbekten kenara, simetriyi bozar)
    j = 0 if i == 2 else 2                         # işaretin uzandığı dik eksen
    isaret_m = nok(-gobek * 4.75); isaret_m[j] += r * 0.62
    boyut = [0, 0, 0]; boyut[i] = 0.6; boyut[j] = r * 0.7; boyut[3 - i - j] = 1.6
    return [silindir(f"{on}_dis", nok(-3.5), nok(3.5), r - 0.25, "al", p["kutle"] * 0.6),
            silindir(f"{on}_f1", nok(3.5), nok(4.5), r + 1.5, "al", p["kutle"] * 0.1),
            silindir(f"{on}_f2", nok(-4.5), nok(-3.5), r + 1.5, "al", p["kutle"] * 0.1),
            silindir(f"{on}_gobek", nok(gobek * 4.5), nok(gobek * 10), max(r * 0.6, 6.5), "al", p["kutle"] * 0.2),
            kutu(f"{on}_isaret", isaret_m, boyut, "motor", 0.1)]


def kayis(on, c1, r1, c2, r2, duzlem, renk="kayis"):
    """İki kasnağı saran açık kayış: düz kollar kutu, sarım kısımları kasnak üstünde halka."""
    i, j = duzlem  # kayışın döndüğü düzlemin iki ekseni (ör. (0,1) = xy)
    k = 3 - i - j
    dx, dy = c2[i] - c1[i], c2[j] - c1[j]
    d = math.hypot(dx, dy); ux, uy = dx / d, dy / d
    g = []
    for s in (+1, -1):
        # dış teğet: iki çemberde aynı normal, u'dan ±acos((r1-r2)/d) dönük
        ang = s * math.acos((r1 - r2) / d)
        nx = ux * math.cos(ang) - uy * math.sin(ang)
        ny = ux * math.sin(ang) + uy * math.cos(ang)
        a = list(c1); b = list(c2)
        a[i] += nx * r1; a[j] += ny * r1; b[i] += nx * r2; b[j] += ny * r2
        uz = math.dist(a, b); orta = [(p + q) / 2 for p, q in zip(a, b)]
        aci = math.degrees(math.atan2(b[j] - a[j], b[i] - a[i]))
        boyut = [0, 0, 0]; boyut[i] = uz; boyut[j] = P["kayis200"]["kalinlik"]; boyut[k] = 6
        # kutuyu düzlem içinde döndür
        eks = [0, 0, 0]; eks[k] = 1
        g.append(kutu(f"{on}_kol{s}", orta, boyut, renk, 2,
                      axisangle=f"{eks[0]} {eks[1]} {eks[2]} {aci:.4f}"))
    for n, (c, r) in enumerate(((c1, r1), (c2, r2))):
        a = list(c); b = list(c); a[k] -= 3; b[k] += 3
        g.append(silindir(f"{on}_sarim{n}", a, b, r + 0.7, renk, 1))
    return g


def rulman(on, merkez, eksen):
    p = P["rulman608"]; i = "xyz".index(eksen)
    a = list(merkez); b = list(merkez); a[i] -= p["genislik"] / 2; b[i] += p["genislik"] / 2
    return silindir(on, a, b, p["dis"] / 2, "celik", p["kutle"])


def kelepce(on, merkez, eksen):
    p = P["kelepce8"]; i = "xyz".index(eksen)
    a = list(merkez); b = list(merkez); a[i] -= p["genislik"] / 2; b[i] += p["genislik"] / 2
    return silindir(on, a, b, p["dis"] / 2, "al", p["kutle"])


def as5600(on, kart_merkez, eksen_yonu):
    """AS5600 kartı; eksen_yonu: kart normalinin mıknatısa baktığı yön ('+z', '-y')."""
    a, b, t = P["as5600"]["boyut"]; i = "xyz".index(eksen_yonu[1])
    d = [a, a, a]; d[i] = t
    s = 1 if eksen_yonu[0] == "+" else -1
    cip = list(kart_merkez); cip[i] += s * 1.3
    dc = [4, 4, 4]; dc[i] = 1.0
    return [kutu(f"{on}_kart", kart_merkez, d, "as5600", P["as5600"]["kutle"]),
            kutu(f"{on}_cip", cip, dc, "motor", 0.1)]


def tetik_site(ad, pos):
    return f'<site name="{ad}" pos="{m(*pos)}" size="0.002" rgba="1 1 0 0"/>'


def istasyon(on, x=0.0, y=0.0, yaw_deg=0.0):
    """Tek istasyonun <body> metni ve kablo tendonları."""
    H = SEHPA_H
    z0 = H + TABAN_KALINLIK      # gimbal tabanının üst yüzü
    zt = H + TILT_YUKSEKLIK      # tilt ekseni
    C = EKSEN_MESAFESI
    r20, r60 = D20 / 2, D60 / 2
    g = []  # sabit (istasyona bağlı) geomlar
    S = []  # siteler (kablo uçları)

    # ---------------- Bosch BT 160 sehpa ----------------
    bacak_kutle = (P["bt160"]["kutle"] - 900) / 3
    g.append(silindir(f"{on}_sehpa_bas", (0, 0, H - 45), (0, 0, H), 55, "sehpa", 900))
    for n, aci in enumerate((180, 60, -60)):
        c, s = math.cos(math.radians(aci)), math.sin(math.radians(aci))
        ust = (40 * c, 40 * s, H - 40); alt = (AYAK_YARICAPI * c, AYAK_YARICAPI * s, 15)
        g.append(geom(f"{on}_bacak{n}", "capsule", "sehpa", bacak_kutle,
                      fromto=m(*ust, *alt), size=m(AYAK_CAPI / 2)))
        g.append(geom(f"{on}_ayak{n}", "sphere", "motor", 50, pos=m(*alt), size=m(18)))
    g.append(silindir(f"{on}_vida58", (0, 0, H), (0, 0, H + 8), 7.9, "celik", 10))

    # ---------------- gimbal tabanı (sabit) ----------------
    g.append(kutu(f"{on}_taban", (-25, 0, H + TABAN_KALINLIK / 2), (150, 100, TABAN_KALINLIK),
                  "petgcf", 110))
    # AS5600 (pan): tabanın üstünde, mıknatısa (yukarı) bakar
    g += as5600(f"{on}_enk_pan", (0, 0, z0 + 0.8), "+z")
    # alt rulman bloğu iki ayak üstünde, enkoder ortada görünür kalır
    for s in (+1, -1):
        g.append(kutu(f"{on}_ayakcik{s}", (0, s * 17, z0 + 9), (40, 6, 18), "petgcf", 6))
    g.append(kutu(f"{on}_altblok", (0, 0, z0 + 25), (40, 40, 14), "petgcf", 18))
    g.append(rulman(f"{on}_rulman_pan_alt", (0, 0, z0 + 25), "z"))
    # pan kulesi: ön duvar + iki yan duvar + üst köprü (U kesit); arka (-x) kayış için açık
    g.append(kutu(f"{on}_kule_on", (26, 0, z0 + 31.5), (6, 56, 63), "petgcf", 22))
    for s in (+1, -1):
        g.append(kutu(f"{on}_kule_yan{s}", (7.5, s * 25, z0 + 31.5), (43, 6, 63), "petgcf", 16))
    g.append(kutu(f"{on}_kopru", (4.5, 0, z0 + 70), (49, 56, 14), "petgcf", 28))
    g.append(rulman(f"{on}_rulman_pan_ust", (0, 0, z0 + 70), "z"))
    # pan motoru: arkada (-x), mil yukarı, kayış düzlemi z0+44
    kayis_z = z0 + 50
    mg, yuz = nema17(f"{on}_motor_pan", (-C, 0, z0 + 17), "+z")
    g += mg
    g += kasnak(f"{on}_k20_pan", (-C, 0, kayis_z), "z", 20)
    g += kayis(f"{on}_kayis_pan", (-C, 0, kayis_z), r20, (0, 0, kayis_z), r60, (0, 1))
    # kablo noktaları: plakanın arka kenarından aşağı, sehpa başının dışından bacağa
    S.append(f'<site name="{on}_s_motor_pan" pos="{m(-C - 21, 0, z0 + 10)}" size="0.002"/>')
    S.append(f'<site name="{on}_s_enk_pan" pos="{m(-11, 0, z0 + 2)}" size="0.002"/>')
    S.append(f'<site name="{on}_s_enk_pan_arka" pos="{m(-24, 0, z0 + 2)}" size="0.002"/>')
    S.append(f'<site name="{on}_s_enk_pan_yan" pos="{m(-24, -34, z0 + 2)}" size="0.002"/>')
    S.append(f'<site name="{on}_s_taban_kenar" pos="{m(-106, 0, z0 + 2)}" size="0.002"/>')
    S.append(f'<site name="{on}_s_taban_kenar_y" pos="{m(-106, -34, z0 + 2)}" size="0.002"/>')
    S.append(f'<site name="{on}_s_taban_alt" pos="{m(-106, 0, H - 55)}" size="0.002"/>')

    # ---------------- pan gövdesi (dönen) ----------------
    pan = []
    pan.append(geom(f"{on}_miknatis_pan", "cylinder", "miknatis", 0.5,
                    fromto=m(0, 0, z0 + 1.6 + 1.5, 0, 0, z0 + 1.6 + 1.5 + 2.5), size=m(3)))
    pan.append(silindir(f"{on}_mil_pan", (0, 0, z0 + 5.6), (0, 0, zt - 55), 4, "celik",
                        7850 * math.pi * 0.004 ** 2 * 0.09 * 1000))
    pan += kasnak(f"{on}_k60_pan", (0, 0, kayis_z), "z", 60)
    pan.append(kelepce(f"{on}_kel_pan1", (0, 0, z0 + 36), "z"))
    # çatal (tilt yoke): uzun sıkma göbeği (üst kelepçe yerine) + kalın taban + iki kol + arka duvar
    # = U kutu. Arka duvar tilt ekseninden 34 mm uzakta; kameranın dönme yarıçapı ~31 mm.
    cat_alt = zt - 60
    kol_dis = KOL_IC + KOL_KALINLIK
    pan.append(silindir(f"{on}_catal_gobek", (0, 0, z0 + 78), (0, 0, cat_alt), 14, "petgcf", 12))
    pan.append(kutu(f"{on}_catal_taban", (0, 0, cat_alt + 7), (80, 2 * kol_dis, 14), "petgcf", 50))
    kol_h = zt + 18 - cat_alt - 14
    for s in (+1, -1):
        yk = s * (KOL_IC + KOL_KALINLIK / 2)
        pan.append(kutu(f"{on}_kol{s}", (0, yk, cat_alt + 14 + kol_h / 2), (44, KOL_KALINLIK, kol_h),
                        "petgcf", 30))
        pan.append(rulman(f"{on}_rulman_tilt{s}", (0, yk, zt), "y"))
    pan.append(kutu(f"{on}_catal_arka", (-37, 0, cat_alt + 14 + kol_h / 2), (6, 2 * KOL_IC, kol_h),
                    "petgcf", 18))
    # tilt motoru: +y kolunun dışında, eksenin 58,6 mm altında, mil -y yönünde
    ty_kayis = KOL_IC + KOL_KALINLIK + 0.5 + 8 + 11  # kol + kelepçe + 60 diş göbeği → dişli ortası
    motor_y = ty_kayis + 10 + 4 + 17                  # 20 diş göbeği + 4 mm motor yüz plakası
    mg, _ = nema17(f"{on}_motor_tilt", (0, motor_y, zt - C), "-y")
    pan += mg
    pan += kasnak(f"{on}_k20_tilt", (0, ty_kayis, zt - C), "y", 20, gobek=+1)
    pan += kayis(f"{on}_kayis_tilt", (0, ty_kayis, zt - C), r20, (0, ty_kayis, zt), r60, (2, 0))
    # motor braketi: kapalı kutu = alt raf + iki yan perde + yüz plakası, hepsi kola ve tabana bağlı
    br_alt = zt - C - 21 - 6
    br_ust = zt - C + 21 + 6
    br_uc = motor_y + 17
    br_h = br_ust - br_alt
    pan.append(kutu(f"{on}_braket_raf", (0, (kol_dis + br_uc) / 2, br_alt + 3), (60, br_uc - kol_dis, 6),
                    "petgcf", 14))
    for s in (+1, -1):
        pan.append(kutu(f"{on}_braket_perde{s}", (s * 27, (kol_dis + br_uc) / 2, br_alt + br_h / 2),
                        (6, br_uc - kol_dis, br_h), "petgcf", 12))
    pan.append(kutu(f"{on}_braket_yuz", (0, motor_y - 19, zt - C), (48, 4, 48), "petgcf", 6))
    # tilt AS5600: -y kolunun dışında, mile bakar
    enk_y = -(KOL_IC + KOL_KALINLIK + 3 + 2.5 + 1.5 + 0.8)
    pan += as5600(f"{on}_enk_tilt", (0, enk_y, zt), "+y")
    tut_y = enk_y - 0.8 - 2
    pan.append(kutu(f"{on}_enk_tutucu", (0, tut_y, zt), (30, 4, 30), "petgcf", 4))
    pan.append(kutu(f"{on}_enk_ayak", (0, (tut_y - 2 - kol_dis) / 2, zt + 17),
                    (30, -tut_y + 2 - kol_dis, 4), "petgcf", 2))
    S_pan = [f'<site name="{on}_s_motor_tilt" pos="{m(0, motor_y + 19, zt - C)}" size="0.002"/>',
             f'<site name="{on}_s_motor_tilt_yan" pos="{m(-36, motor_y + 19, zt - C - 10)}" size="0.002"/>',
             f'<site name="{on}_s_catal_ym" pos="{m(-46, 44, cat_alt - 2)}" size="0.002"/>',
             f'<site name="{on}_s_enk_tilt" pos="{m(0, enk_y - 5, zt - 15)}" size="0.002"/>',
             f'<site name="{on}_s_enk_tilt_yan" pos="{m(-46, enk_y - 5, zt - 15)}" size="0.002"/>',
             f'<site name="{on}_s_catal_ye" pos="{m(-46, -44, cat_alt - 2)}" size="0.002"/>',
             f'<site name="{on}_s_catal_ust" pos="{m(-36, 0, zt + 27)}" size="0.002"/>',
             f'<site name="{on}_s_catal_arka" pos="{m(-46, 0, zt + 12)}" size="0.002"/>',
             f'<site name="{on}_s_catal" pos="{m(-46, 0, cat_alt - 2)}" size="0.002"/>']

    # ---------------- tilt gövdesi (kamera) ----------------
    tilt = []
    tilt.append(silindir(f"{on}_mil_tilt", (0, enk_y + 0.8 + 1.5 + 2.5, 0), (0, ty_kayis + 5, 0), 4,
                         "celik", 30))
    tilt.append(geom(f"{on}_miknatis_tilt", "cylinder", "miknatis", 0.5,
                     fromto=m(0, enk_y + 0.8 + 1.5, 0, 0, enk_y + 0.8 + 1.5 + 2.5, 0), size=m(3)))
    tilt += kasnak(f"{on}_k60_tilt", (0, ty_kayis, 0), "y", 60)
    tilt.append(kelepce(f"{on}_kel_tilt", (0, KOL_IC + KOL_KALINLIK + 4.5, 0), "y"))
    # kamera beşiği: iki yan plaka + arka kapak; optik eksen tilt ve pan eksenlerinden geçer
    for s in (+1, -1):
        tilt.append(kutu(f"{on}_besik{s}", (-6, s * (KOL_IC - 3), 0), (30, 4, 46), "petg", 8))
    tilt.append(kutu(f"{on}_besik_arka", (-19, 0, 0), (4, 2 * KOL_IC - 2, 46), "petg", 8))
    kb = P["b0332"]["boyut"]
    tilt.append(kutu(f"{on}_kamera_kart", (-8, 0, 0), (kb[2], kb[0], kb[1]), "kamera", P["b0332"]["kutle"]))
    tilt.append(kutu(f"{on}_lens_yuva", (-1, 0, 0), (12, 16, 16), "motor", 4))
    L = P["lens8mm"]
    tilt.append(silindir(f"{on}_lens", (5, 0, 0), (5 + L["boy"], 0, 0), L["cap"] / 2, "lens", L["kutle"]))
    tilt.append(silindir(f"{on}_lens_cam", (5 + L["boy"], 0, 0), (5.5 + L["boy"], 0, 0), 4.5, "kamera", 0.1,
                         contype="0", conaffinity="0"))
    # OV9281 + 8 mm: dikey görüş 2·atan(800·3 µm / 2 / 8 mm)
    b = P["b0332"]; fovy = 2 * math.degrees(math.atan(b["cozunurluk"][1] * b["piksel_um"] / 2000 / L["odak"]))
    kamera = (f'<camera name="{on}_kamera" pos="{m(5 + L["boy"] + 1, 0, 0)}" xyaxes="0 -1 0 0 0 1" '
              f'fovy="{fovy:.3f}" resolution="{b["cozunurluk"][0]} {b["cozunurluk"][1]}"/>')
    S_tilt = [f'<site name="{on}_s_kamera" pos="{m(-23, 0, 14)}" size="0.002"/>']

    # ---------------- arka bacak üzerindeki donanım ----------------
    # Elektronik kutusu, acil stop ve sigorta arka bacağa (operatör tarafı, -x) boru kelepçeleriyle
    # bağlanır; kutular bacağın eğimine paralel durur. Kablolar bacak boyunca kablo bağlarıyla iner.
    e = []
    b_ust = np.array([-40.0, 0, H - 40]); b_alt = np.array([-AYAK_YARICAPI, 0, 15.0])
    yukari = (b_ust - b_alt) / np.linalg.norm(b_ust - b_alt)        # bacak ekseni, yukarı
    disari = np.array([-yukari[2], 0, yukari[0]])                    # bacağa dik, sehpanın dışına
    yan = np.cross(yukari, disari)
    eksen_xy = " ".join(f"{v:.5f}" for v in (*disari, *yan))
    bacak_r = AYAK_CAPI / 2

    def bacak(z, d=0.0, yanal=0.0):
        """Arka bacak ekseninde z yüksekliğindeki nokta; dışarı d mm, yana yanal mm kaydırılmış (mm)."""
        t = (z - b_alt[2]) / (b_ust[2] - b_alt[2])
        return b_alt + t * (b_ust - b_alt) + d * disari + yanal * yan

    def cerceve(ad, z, d, icerik, yanal=0.0):
        return (f'<frame name="{ad}" pos="{m(*bacak(z, d, yanal))}" xyaxes="{eksen_xy}">'
                f'{"".join(icerik)}</frame>')

    KY = bacak_r + 6.5          # kablolar bacağın yanından iner: kelepçe bileziklerine ve kutulara değmez

    def kelepce_bilezik(on_ad, x_bacak, zz, kutu_arka):
        """Bacağı saran boru kelepçesi + kutuya uzanan köprü (yerel çerçevede)."""
        kopru_bas = x_bacak + bacak_r + 2
        return [silindir(f"{on_ad}_bilezik", (x_bacak, 0, zz - 6), (x_bacak, 0, zz + 6), bacak_r + 4.5, "petg", 6),
                kutu(f"{on_ad}_kopru", ((kopru_bas + kutu_arka) / 2, 0, zz), (kutu_arka - kopru_bas + 2, 20, 12),
                     "petg", 3)]

    # elektronik kutusu: 64 × 112 × 132 mm, iç: NUCLEO, güç–sürücü kartı (2× TMC2209, kondansatör,
    # klemens, 1N5822). Yerel x = bacaktan dışarı, z = bacak boyunca yukarı.
    ez, ed = 750.0, bacak_r + 6 + 32
    nb, pb, tb = P["nucleo"]["boyut"], P["pertinaks"]["boyut"], P["tmc2209"]["boyut"]
    ic = [kutu(f"{on}_ekutu", (0, 0, 0), (64, 112, 132), "kutu", 120)]
    for ek, zz in (("a", -46), ("u", 46)):
        ic += kelepce_bilezik(f"{on}_ekutu_kel{ek}", -ed, zz, -32)
    ic.append(kutu(f"{on}_nucleo", (-18, 0, 0), (1.6, nb[0], nb[1]), "nucleo", P["nucleo"]["kutle"]))
    ic.append(kutu(f"{on}_nucleo_mcu", (-16.6, 0, -5), (1.2, 10, 10), "motor", 1))
    ic.append(kutu(f"{on}_pertinaks", (4, 0, 0), (1.6, pb[0], pb[1]), "pertinaks", P["pertinaks"]["kutle"]))
    for n, yy in enumerate((-17, 17)):
        ic.append(kutu(f"{on}_tmc{n}", (7.8, yy, 15), (6, tb[0], tb[1]), "tmc", 4))
        ic.append(kutu(f"{on}_tmc{n}_sogutucu", (14.8, yy, 15), (8, 9, 9), "al", 2))
        ic.append(silindir(f"{on}_kond{n}", (4.8, yy, -22), (15.8, yy, -22), 3.15, "motor", 1))
    for n, yy in enumerate((-22, 0, 22)):
        ic.append(kutu(f"{on}_klemens{n}", (10, yy, -38), (10, 10.2, 9), "petg" if n else "pertinaks", 2))
    ic.append(silindir(f"{on}_diyot", (6, -8, -30), (6, 4, -30), 2.6, "motor", 1))
    for n, (yy, zz) in enumerate(((0, 66), (-25, 66), (20, -66), (-20, -66))):   # kablo rakorları
        ic.append(silindir(f"{on}_rakor{n}", (0, yy, zz), (0, yy, zz + (6 if zz > 0 else -6)), 5, "motor", 1))
    ic += [f'<site name="{on}_s_ekutu_ust" pos="{m(0, 0, 72)}" size="0.002"/>',
           f'<site name="{on}_s_ekutu_acil" pos="{m(0, -25, 72)}" size="0.002"/>',
           f'<site name="{on}_s_ekutu_alt" pos="{m(0, 20, -72)}" size="0.002"/>',
           f'<site name="{on}_s_ekutu_guc" pos="{m(0, -20, -72)}" size="0.002"/>']
    e.append(cerceve(f"{on}_ekutu_c", ez, ed, ic))

    # acil stop: elektronik kutusunun üstünde, ~1 m (bele yakın, uzanmadan basılır); mantar dışarı bakar.
    # Gri PETG kutu + sarı ön plaka (acil stop işareti) + 40 mm kırmızı mantar, NC kontak kutunun içinde.
    az, adx = 1020.0, bacak_r + 6 + 25
    ic = [kutu(f"{on}_acil_kutu", (0, 0, 0), (50, 60, 60), "petg", 50),
          kutu(f"{on}_acil_plaka", (25.5, 0, 0), (1, 58, 58), "sari", 3),
          silindir(f"{on}_acil_govde", (26, 0, 0), (33, 0, 0), 11, "motor", 5),
          silindir(f"{on}_acil_mantar", (33, 0, 0), (45, 0, 0), 20, "kirmizi", 15),
          silindir(f"{on}_acil_rakor", (0, 0, -30), (0, 0, -36), 4.5, "motor", 1),
          f'<site name="{on}_s_acil" pos="{m(0, 0, -38)}" size="0.002"/>']
    ic += kelepce_bilezik(f"{on}_acil_kel", -adx, 0, -25)
    e.append(cerceve(f"{on}_acil_c", az, adx, ic))

    # sigorta: hat tipi yuva, güç kablosu üstünde, bacak boyunca
    sz, sd = 445.0, 0.0
    ic = [silindir(f"{on}_sigorta", (0, 0, -25), (0, 0, 25), 4.5, "petg", 3),
          silindir(f"{on}_sigorta_kapak", (0, 0, 8), (0, 0, 25), 5.0, "motor", 1),
          f'<site name="{on}_s_sigorta_b" pos="{m(0, 0, -27)}" size="0.002"/>',
          f'<site name="{on}_s_sigorta_a" pos="{m(0, 0, 27)}" size="0.002"/>']
    e.append(cerceve(f"{on}_sigorta_c", sz, sd, ic, yanal=KY))

    # kablo bağları (bacağı saran ince halkalar) ve kabloların geçtiği noktalar
    for n, zz in enumerate((1180.0, 905.0, 620.0, 470.0, 420.0, 300.0, 90.0)):
        # kablo bağı bacağı ve yanındaki kablo demetini birlikte sarar
        r_bag = (bacak_r + KY + 3) / 2 + (2.5 if zz in (420.0, 470.0) else 0)
        e.append(silindir(f"{on}_kablo_bagi{n}", bacak(zz - 2, 0, KY / 2 - 1), bacak(zz + 2, 0, KY / 2 - 1),
                          r_bag + 1.5, "motor", 0.5))
    for ad_, zz in (("ust", 1180), ("kutu", 835), ("kutu_alt", 675), ("guc", 300), ("dip", 90)):
        S.append(f'<site name="{on}_s_bacak_{ad_}" pos="{m(*bacak(zz, 0, KY))}" size="0.002"/>')

    # 12 V adaptör yerde, arka ayağın yanında
    ad = P["adaptor"]["boyut"]
    dis_yan = 1 if y > 0 else -1          # adaptör, masaya giden kabloların ters tarafında (sınıfın dış yanı)
    adp = (-AYAK_YARICAPI - 170, dis_yan * 170, ad[2] / 2)
    e.append(kutu(f"{on}_adaptor", adp, ad, "motor", P["adaptor"]["kutle"]))
    S.append(f'<site name="{on}_s_adaptor" pos="{m(adp[0] + ad[0] / 2 + 2, adp[1], 6)}" size="0.002"/>')
    S.append(f'<site name="{on}_s_adaptor_sebeke" pos="{m(adp[0] - ad[0] / 2 - 2, adp[1], 6)}" size="0.002"/>')
    S.append(f'<site name="{on}_s_yer1" pos="{m(-AYAK_YARICAPI - 30, -45, 3)}" size="0.002"/>')
    S.append(f'<site name="{on}_s_usb_yer" pos="{m(-AYAK_YARICAPI - 100, -80, 3)}" size="0.002"/>')

    Jr = P_KAYIS["rotor_ataleti"]
    # motor rotorları ayrı eklem: kayış esnek, motor ile eksen arasında yay (gimbal_takip.py)
    rotor_pan = (f'<body name="{on}_pan_rotor" pos="{m(-C, 0, z0 + 17)}">'
                 f'<joint name="{on}_pan_rotor" type="hinge" axis="0 0 1" damping="0.001"/>'
                 f'<inertial pos="0 0 0" mass="0.001" diaginertia="{Jr / 1.5:.3g} {Jr / 1.5:.3g} {Jr}"/></body>')
    rotor_tilt = (f'<body name="{on}_tilt_rotor" pos="{m(0, motor_y, zt - C)}">'
                  f'<joint name="{on}_tilt_rotor" type="hinge" axis="0 1 0" damping="0.001"/>'
                  f'<inertial pos="0 0 0" mass="0.001" diaginertia="{Jr / 1.5:.3g} {Jr} {Jr / 1.5:.3g}"/></body>')
    govde = f"""
  <body name="{on}" pos="{m(x * 1000, y * 1000, 0)}" euler="0 0 {yaw_deg}">
    {"".join(g)}
    {"".join(e)}
    {"".join(S)}
    {rotor_pan}
    <body name="{on}_pan" pos="0 0 0">
      <joint name="{on}_pan" type="hinge" axis="0 0 1" pos="0 0 0" damping="0.002" frictionloss="0.004"/>
      {"".join(pan)}
      {rotor_tilt}
      {"".join(S_pan)}
      <body name="{on}_tilt" pos="{m(0, 0, zt)}">
        <joint name="{on}_tilt" type="hinge" axis="0 1 0" pos="0 0 0"
               damping="0.002" frictionloss="0.004" range="-60 80"/>
        {"".join(tilt)}
        {kamera}
        {"".join(S_tilt)}
      </body>
    </body>
  </body>"""

    def kablo(ad, siteler, renk, w=2.5):
        s = "".join(f'<site site="{on}_{x}"/>' for x in siteler)
        return f'<spatial name="{on}_{ad}" width="{w / 1000}" rgba="{renk}">{s}</spatial>'

    kablolar = [   # gimbal → baş altı → bacak boyunca kablo bağları → kutular / yer
        kablo("k_motor_pan", ["s_motor_pan", "s_taban_kenar", "s_taban_alt", "s_bacak_ust", "s_bacak_kutu",
                              "s_ekutu_ust"], "0.2 0.2 0.7 1"),
        kablo("k_enk_pan", ["s_enk_pan", "s_enk_pan_arka", "s_enk_pan_yan", "s_taban_kenar_y", "s_taban_alt",
                            "s_bacak_ust", "s_bacak_kutu", "s_ekutu_ust"], "0.8 0.5 0.1 1", 1.8),
        kablo("k_motor_tilt", ["s_motor_tilt", "s_motor_tilt_yan", "s_catal_ym", "s_catal", "s_taban_kenar",
                               "s_taban_alt", "s_bacak_ust", "s_bacak_kutu", "s_ekutu_ust"], "0.2 0.2 0.7 1"),
        kablo("k_enk_tilt", ["s_enk_tilt", "s_enk_tilt_yan", "s_catal_ye", "s_catal", "s_taban_kenar",
                             "s_taban_alt", "s_bacak_ust", "s_bacak_kutu", "s_ekutu_ust"], "0.8 0.5 0.1 1", 1.8),
        kablo("k_usb_kamera", ["s_kamera", "s_catal_ust", "s_catal_arka", "s_catal", "s_taban_kenar", "s_taban_alt",
                               "s_bacak_ust", "s_bacak_dip", "s_usb_yer"], "0.1 0.1 0.1 1", 3.5),
        kablo("k_guc", ["s_adaptor", "s_yer1", "s_bacak_dip", "s_bacak_guc", "s_sigorta_b"], "0.1 0.1 0.1 1", 3.5),
        kablo("k_guc2", ["s_sigorta_a", "s_bacak_kutu_alt", "s_ekutu_guc"], "0.6 0.05 0.05 1", 2.5),
        kablo("k_acil", ["s_ekutu_acil", "s_acil"], "0.6 0.05 0.05 1", 2.5),
        kablo("k_usb_nucleo", ["s_ekutu_alt", "s_bacak_kutu_alt", "s_bacak_dip", "s_usb_yer"], "0.1 0.1 0.1 1", 3.0),
    ]
    # motor mil torku (N·m) rotor eklemine; kayış torku gimbal_takip.py'de iki eklem arasına uygulanır
    aktuator = (f'<motor name="{on}_pan_tork" joint="{on}_pan_rotor" gear="1"/>'
                f'<motor name="{on}_tilt_tork" joint="{on}_tilt_rotor" gear="1"/>')
    return govde, "".join(kablolar), aktuator


VARSAYILAN_DUNYA = """
    <light pos="0 0 3" dir="0 0 -1" diffuse="0.6 0.6 0.6" castshadow="true"/>
    <light pos="2 -2 3" dir="-1 1 -1.5" diffuse="0.3 0.3 0.3"/>
    <geom name="zemin" type="plane" size="5 5 0.1" material="zemin"/>"""


def sahne(istasyonlar, dunya=VARSAYILAN_DUNYA, ek_tendon="", ek_aktuator=""):
    """dunya: ışıklar, zemin ve istasyon dışındaki bütün nesneler (sınıf, dizüstü, drone)."""
    govdeler, tendonlar, aktuatorler = zip(*istasyonlar)
    return f"""<mujoco model="beystar">
  <compiler angle="degree"/>
  <default><geom contype="0" conaffinity="0"/></default>
  <option timestep="0.0005" gravity="0 0 -9.81"/>
  <visual>
    <global offwidth="1920" offheight="1200"/>
    <map znear="0.0005"/>
    <quality shadowsize="8192" offsamples="8"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.5 0.5 0.5"/>
  </visual>
  <asset>
    <texture name="zemin" type="2d" file="{DOKU}/zemin.png"/>
    <material name="zemin" texture="zemin" texuniform="true" texrepeat="0.8333 0.8333" reflectance="0.05"
              rgba="0.80 0.79 0.76 1"/>{MALZEME_XML}
    <texture name="gok" type="skybox" builtin="gradient" rgb1="0.85 0.88 0.92" rgb2="0.55 0.60 0.68" width="256" height="256"/>
  </asset>
  <worldbody>
    {dunya}
    {"".join(govdeler)}
  </worldbody>
  <tendon>{"".join(tendonlar)}{ek_tendon}</tendon>
  <actuator>{"".join(aktuatorler)}{ek_aktuator}</actuator>
</mujoco>"""


if __name__ == "__main__":
    xml = sahne([istasyon("ist1")])
    (KLASOR / "istasyon.xml").write_text(xml, encoding="utf-8")
    import mujoco
    model = mujoco.MjModel.from_xml_path(str(KLASOR / "istasyon.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for ad in ("ist1_pan", "ist1_tilt"):
        b = model.body(ad).id
        print(f"{ad}: kütle (alt gövdelerle) {model.body_subtreemass[b] * 1000:.0f} g")
    print("istasyon toplam:", f"{model.body_subtreemass[model.body('ist1').id]:.2f} kg")
