"""A deneyi sahte veri üreticisi — protokol 2.2, Berkay'ın deney yazılımının dosya düzeninde.

  KOK/stereo_B025/stereo.yaml   KOK/olcum_B025/olcum.csv, ozet.csv   (B050, B100 aynı; --duzen eski: KOK/B025/{stereo,olcum})
  KOK/nokta_tablosu.csv   baz_m, nokta, x_hedef_m, z_hedef_m, x_gercek_m, z_gercek_m, lazer_m, not
                          lazer_m = 3 okumanın ortalaması, topun YÜZEYİNE (yarıçap eklenmemiş)
  KOK/p1_lazer.csv        tekrar, lazer_m   (B = 1 m, P1'in 10 yerleştirmesi; her birinde lazer yeniden)
  KOK/sahte_gercek.json   üretimde kullanılan gerçek değerler (yalnız doğrulama)

Hata yapısı:
  * tespit hatası: (baz, nokta) başına 4 piksele BİR KEZ N(0, σ_px²); bütün karelerde ve yeniden yerleştirmelerde aynı
  * kare gürültüsü küçük; yerleştirme hatası topu oynatır ama lazer de aynı topu ölçtüğü için mesafe hatasına girmez
  * lazer hatası: her (baz, nokta) okumasında N(0, σ_lazer²) (3 okumanın ortalaması); lazer orijini sabit kayık
  * isteğe bağlı: disparite ofseti c (px), ölçek hatası (T'nin yaml'da yanlış ölçeklenmesi), model çarpanı, yaw
  * başarısız kayıt (geçerli kare < 24) aynı adla yeniden kaydedilir; başarısız olan EKSİ tekrar numarası alır
"""
from __future__ import annotations

import sys
try:                                    # Windows konsolu (cp1254) σ, √ gibi karakterlerde çökmesin
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from stereo_model import Izdusum, berkay_stereo

BERKAY = Path(__file__).resolve().parents[3] / "software" / "stereo"
R_TOP = 0.0335
IZGARA = {
    "P0": (0.0, 1.0), "P1": (0.0, 1.5), "P2": (0.0, 2.0), "P3": (0.0, 3.0),
    "P4": (-0.5, 3.0), "P5": (0.5, 3.0), "P6": (0.0, 4.0), "P7": (-0.5, 4.0),
    "P8": (0.5, 4.0), "P9": (0.0, 5.0), "P10": (-0.5, 5.0), "P11": (0.5, 5.0),
    "P12": (-1.0, 5.0), "P13": (1.0, 5.0),
}
BAZLAR = [0.25, 0.5, 1.0]
OLCUM_SUTUN = ["oturum", "baz_m", "kalibrasyon_dosyasi", "nokta", "tekrar", "i", "kare_no_L", "kare_no_R",
               "pos_L_ms", "pos_R_ms", "t_L_s", "t_R_s", "uL_A", "vL_A", "uR_A", "vR_A", "uL_B", "vL_B",
               "uR_B", "vR_B", "cap_L_px", "cap_R_px", "epipolar_px", "x_m", "y_m", "z_m", "mesafe_m", "pozlama",
               "ton_alt", "ton_ust", "doy_alt", "par_alt", "dosya_L", "dosya_R"]
OZET_SUTUN = ["oturum", "nokta", "tekrar", "bulunan", "x_m", "y_m", "z_m", "mesafe_m",
              "std_mesafe_cm", "std_z_cm", "beklenen_cm", "zaman"]


def rot(ax, ay, az):
    ax, ay, az = np.radians([ax, ay, az])
    Rx = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)], [0, np.sin(ax), np.cos(ax)]])
    Ry = np.array([[np.cos(ay), 0, np.sin(ay)], [0, 1, 0], [-np.sin(ay), 0, np.cos(ay)]])
    Rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def kamera_uret(B, rng):
    K = lambda f, cx, cy: np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    R = rot(*rng.normal(0, 0.3, 3))
    C2 = np.array([B * (1 + rng.normal(0, 0.003)), rng.normal(0, 0.003), rng.normal(0, 0.003)])
    f = 1450 + rng.normal(0, 15)
    return Izdusum(K1=K(f + rng.normal(0, 4), 650 + rng.normal(0, 8), 355 + rng.normal(0, 5)),
                   D1=np.array([0.0, -0.02, -0.008, 0.0, 0.0]),
                   K2=K(f + rng.normal(0, 4), 660 + rng.normal(0, 8), 350 + rng.normal(0, 5)),
                   D2=np.array([-0.005, 0.03, -0.008, -0.003, 0.0]), R=R, T=-R @ C2), C2


def uret(kok, seed=1, sigma_px=0.5, sigma_kare=0.12, sigma_lazer=0.002, sigma_yer=0.003, c_px=0.0,
         carpan=1.0, yaw_der=0.0, olcek=0.0, p_basarisiz=0.06, p_epi=0.02, duzen="2.1"):
    rng = np.random.default_rng(seed)
    kok = Path(kok); kok.mkdir(parents=True, exist_ok=True)
    lazer_orijin = 0.005                     # lazerin arkası optik merkezlerin ortasından 5 mm önde
    Ryaw = rot(0, yaw_der, 0)
    nt, p1_lazer = [], []
    gercek = {"sigma_px": sigma_px, "sigma_d": float(np.sqrt(2) * sigma_px * carpan), "c_px": c_px,
              "carpan": carpan, "yaw_der": yaw_der, "olcek": olcek, "sigma_lazer": sigma_lazer,
              "sigma_yer": sigma_yer}

    for bi, B in enumerate(BAZLAR):
        kam, C2 = kamera_uret(B, rng)
        ad = f"B{int(round(B * 100)):03d}"
        sdir = kok / (f"stereo_{ad}" if duzen == "2.1" else f"{ad}/stereo")
        odir = kok / (f"olcum_{ad}" if duzen == "2.1" else f"{ad}/olcum")
        sdir.mkdir(parents=True, exist_ok=True); odir.mkdir(parents=True, exist_ok=True)
        yazilan = Izdusum(kam.K1, kam.D1, kam.K2, kam.D2, kam.R, kam.T * (1 + olcek))   # ölçek hatalı kalibrasyon
        yazilan.yaml_yaz(sdir / "stereo.yaml")
        st = berkay_stereo(sdir, BERKAY)

        noktalar = [p for p in IZGARA if not (p == "P0" and B == 1.0)]
        orta = [p for p in noktalar if p != "P3"]
        rng.shuffle(orta)
        orta += ["P1"] * 9 if B == 1.0 else ["P6", "P11"]
        rng.shuffle(orta)
        sira = ["P3"] + orta + ["P3"]

        tespit, tekrar_say, ilk_lazer = {}, {}, {}
        t0 = pd.Timestamp(f"2026-12-21T{10 + 2 * bi:02d}:00:00")
        oturum = f"20261221_{10 + 2 * bi:02d}0000"
        f_ol = open(odir / "olcum.csv", "w", newline="", encoding="utf-8")
        f_oz = open(odir / "ozet.csv", "w", newline="", encoding="utf-8")
        w_ol, w_oz = csv.writer(f_ol), csv.writer(f_oz)
        w_ol.writerow(OLCUM_SUTUN); w_oz.writerow(OZET_SUTUN)
        saat, kare_no, basarisiz_say = 0.0, 0, {}
        for p in sira:
            xh, zh = IZGARA[p]
            yer = rng.normal(0, sigma_yer, 2)
            Xg = np.array([xh + yer[0], 0.0, zh + yer[1]])          # top merkezi, kamera yüksekliğinde
            X_mid = Ryaw @ Xg                                         # iki optik merkezin ortası çerçevesi
            R_gercek = float(np.linalg.norm(X_mid - np.array([0, 0, lazer_orijin])))
            lazer = R_gercek - R_TOP + rng.normal(0, sigma_lazer)    # 3 okumanın ortalaması, yüzeye
            uv0 = kam.izdusur(X_mid + C2 / 2)[0]
            if p not in tespit:
                tespit[p] = rng.normal(0, sigma_px * carpan, 4)
            uv0 = uv0 + tespit[p]
            uv0[2] += c_px
            denemeler = 2 if rng.random() < p_basarisiz else 1
            for dn in range(denemeler):
                basarisiz = dn < denemeler - 1
                if basarisiz:
                    basarisiz_say[p] = basarisiz_say.get(p, 0) + 1
                    tek = -basarisiz_say[p]
                else:
                    tekrar_say[p] = tekrar_say.get(p, 0) + 1
                    tek = tekrar_say[p]
                sonuc = []
                for i in range(30):
                    uv = uv0 + rng.normal(0, sigma_kare, 4)
                    row = dict.fromkeys(OLCUM_SUTUN, "")
                    row.update({"oturum": oturum, "baz_m": f"{st.baz_m:.4f}", "kalibrasyon_dosyasi":
                                f"kayit/stereo_{ad}/stereo.yaml", "nokta": p, "tekrar": tek, "i": i,
                                "kare_no_L": kare_no, "kare_no_R": kare_no, "pos_L_ms": f"{saat * 1000:.3f}",
                                "pos_R_ms": f"{saat * 1000 + 3:.3f}", "t_L_s": f"{saat:.4f}",
                                "t_R_s": f"{saat + 0.003:.4f}", "pozlama": -2, "ton_alt": 25, "ton_ust": 45,
                                "doy_alt": 80, "par_alt": 50, "dosya_L": f"{p}_{tek}_{i:02d}_L.jpg",
                                "dosya_R": f"{p}_{tek}_{i:02d}_R.jpg"})
                    if not (basarisiz and rng.random() < 0.6):
                        pp, mes, epi = st.ucgenle(*uv)
                        if rng.random() < p_epi:
                            epi = 3.5 + rng.random()
                        row.update({k: f"{v:.3f}" for k, v in zip(["uL_A", "vL_A", "uR_A", "vR_A"], uv)})
                        row.update({"cap_L_px": "60.000", "cap_R_px": "60.000", "epipolar_px": f"{epi:.3f}"})
                        if epi <= 3.0:
                            row.update({"x_m": f"{pp[0]:.5f}", "y_m": f"{pp[1]:.5f}", "z_m": f"{pp[2]:.5f}",
                                        "mesafe_m": f"{mes:.5f}"})
                            sonuc.append((*pp, mes))
                    w_ol.writerow([row[k] for k in OLCUM_SUTUN])
                    saat += 1 / 30; kare_no += 1
                saat += 40.0
                zaman = (t0 + pd.Timedelta(seconds=saat)).isoformat(timespec="seconds")
                s = np.array(sonuc)
                if len(s) >= 2:
                    x, y, z, m = s.mean(0)
                    w_oz.writerow([oturum, p, tek, len(s), f"{x:.5f}", f"{y:.5f}", f"{z:.5f}", f"{m:.5f}",
                                   f"{100 * s[:, 3].std(ddof=1):.3f}", f"{100 * s[:, 2].std(ddof=1):.3f}",
                                   f"{st.beklenen_cm(z):.3f}", zaman])
                else:
                    w_oz.writerow([oturum, p, tek, len(s), "", "", "", "", "", "", "", zaman])
                if not basarisiz:
                    if tek == 1:
                        ilk_lazer[p] = lazer
                    if B == 1.0 and p == "P1":
                        p1_lazer.append({"tekrar": tek, "lazer_m": round(lazer, 4)})
        f_ol.close(); f_oz.close()
        for p in noktalar:
            xh, zh = IZGARA[p]
            nt.append({"baz_m": f"{B:.2f}", "nokta": p, "x_hedef_m": xh, "z_hedef_m": zh, "x_gercek_m": "",
                       "z_gercek_m": "", "lazer_m": round(ilk_lazer[p], 4), "not": ""})
    pd.DataFrame(nt).to_csv(kok / "nokta_tablosu.csv", index=False)
    pd.DataFrame(p1_lazer).sort_values("tekrar").to_csv(kok / "p1_lazer.csv", index=False)
    (kok / "sahte_gercek.json").write_text(json.dumps(gercek, indent=2), encoding="utf-8")
    return gercek


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="A deneyi sahte veri üreticisi (protokol 2.2)")
    ap.add_argument("kok")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--c", type=float, default=0.0, help="disparite ofseti (px)")
    ap.add_argument("--carpan", type=float, default=1.0)
    ap.add_argument("--yaw", type=float, default=0.0, help="kameranın ızgaraya göre sapma açısı (derece)")
    ap.add_argument("--olcek", type=float, default=0.0, help="kalibrasyon ölçek hatası (ör. -0.04)")
    ap.add_argument("--duzen", choices=["2.1", "eski"], default="2.1")
    a = ap.parse_args()
    print(uret(a.kok, seed=a.seed, c_px=a.c, carpan=a.carpan, yaw_der=a.yaw, olcek=a.olcek, duzen=a.duzen))
