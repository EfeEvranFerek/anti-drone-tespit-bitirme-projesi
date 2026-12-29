"""A deneyi · her bazdan sonra, düzenek SÖKÜLMEDEN çalıştırılır. Yalnız okur, hiçbir dosyayı değiştirmez.

  python denetle.py --baz 1.00 --olcum kayit/olcum_B100

Bakılanlar: eksik nokta, donmuş kamera, kayıt sırasında kıpırdama, baştaki/sondaki P3 farkı,
P1 tekrar sayısı (1 m) ya da P6/P11 kontrol tekrarı, lazerden %3'ten büyük kaba sapma (tablo doluysa)."""
import argparse
import csv
import os
import sys

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def oku(yol):
    """Excel'in Türkçe kaydını da okur (; ayraç, ondalık virgül)."""
    with open(yol, encoding="utf-8-sig") as f:
        metin = f.read()
    return list(csv.DictReader(metin.splitlines(), delimiter=";" if ";" in metin.splitlines()[0] else ","))


def sayi(s):
    s = (s or "").strip().replace(",", ".")
    return float(s) if s else None


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--baz", type=float, required=True, help="nominal baz, m: 1.00 / 0.25 / 0.50")
ap.add_argument("--olcum", required=True, help="olcum klasörü")
ap.add_argument("--tablo", default=os.path.join("kayit", "nokta_tablosu.csv"))
a = ap.parse_args()

sorun = []
kayit = {}
for r in oku(os.path.join(a.olcum, "olcum.csv")):
    if int(r["tekrar"]) > 0:
        kayit.setdefault((r["nokta"].upper(), int(r["tekrar"])), []).append(r)

mesafe = {}
for (ad, t), rs in kayit.items():
    et = f"{ad} (tekrar {t})"
    d = [float(r["mesafe_m"]) for r in rs if r["mesafe_m"]]
    mesafe[ad, t] = float(np.mean(d))
    for e in "LR":
        tek = len({r[f"kare_no_{e}"] for r in rs})
        if tek < 0.5 * len(rs):
            sorun.append(f"{et}: {e} kamerası DONMUŞ, {len(rs)} satırda yalnız {tek} farklı kare. Ölçüm geçersiz.")
        p = np.array([[float(r[f"u{e}_A"]), float(r[f"v{e}_A"])] for r in rs if r["mesafe_m"]])
        if p.std(axis=0).max() > 1.0:
            sorun.append(f"{et}: {e} görüntüsünde top {p.std(axis=0).max():.1f} px oynuyor (> 1).")
    dt = max(abs(float(r["t_L_s"]) - float(r["t_R_s"])) for r in rs)
    if dt > 0.2:
        sorun.append(f"{et}: L ile R kareleri arasında {1000 * dt:.0f} ms var (> 200).")

tablo = [r for r in oku(a.tablo) if abs(sayi(r["baz_m"]) - a.baz) < 0.01]
if not tablo:
    sorun.append(f"{a.tablo} içinde baz {a.baz} yok.")
lazersiz = 0
for r in tablo:
    ad, laz = r["nokta"].upper(), sayi(r["lazer_m"])
    if (ad, 1) not in mesafe:
        sorun.append(f"{ad}: geçerli kayıt YOK.")
    elif laz is None:
        lazersiz += 1
    elif abs(mesafe[ad, 1] / (laz + 0.0335) - 1) > 0.03:
        sorun.append(f"{ad}: kamera ile lazer + 33,5 mm arasında %3'ten büyük fark (yanlış nokta adı, yanlış okuma, "
                     "donmuş kamera ya da kalibrasyon).")

n = lambda ad: max([t for (x, t) in mesafe if x == ad], default=0)
if n("P3") < 2:
    sorun.append("P3 yalnız bir kez ölçülmüş: sondaki kontrol eksik.")
else:
    fark, sinir = abs(mesafe["P3", n("P3")] - mesafe["P3", 1]), 0.01 / a.baz     # protokol 7.7
    print(f"P3 baş–son farkı {100 * fark:.1f} cm (sınır {100 * sinir:.0f} cm)")
    if fark > sinir:
        sorun.append("P3 baş–son farkı sınırı aşıyor: bir şey kıpırdamış.")
for ad, gerek in ([("P1", 10)] if a.baz > 0.9 else [("P6", 2), ("P11", 2)]):
    if n(ad) < gerek:
        sorun.append(f"{ad}: {n(ad)} geçerli kayıt var, {gerek} gerekli.")
if lazersiz:
    print(f"Not: {lazersiz} noktanın lazer değeri tabloda boş, lazer karşılaştırması onlarda yapılmadı.")
print(f"{len(mesafe)} geçerli kayıt okundu.")
print("SORUN YOK." if not sorun else "SORUNLAR:\n  - " + "\n  - ".join(sorun))
