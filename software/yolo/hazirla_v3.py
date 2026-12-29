"""v3 veri seti: v1 + yakın plan / farklı boyda drone (DUT Anti-UAV, Mendeley Amateur UAV).

Neden (21 Ara): v1 canlı denemede telefondan gösterilen yakın plan drone'u (≥ ~300 px, beyaz zemin, ürün fotoğrafı)
bulamadı. v1 verisi neredeyse yalnız uzak, gökyüzüne karşı küçük drone. v3 tek sınıf (v2'nin çok sınıfı
iyileştirmedi), v1'in bütün kareleri aynen (hardlink) + iki yeni kaynak:
  * DUT Anti-UAV detection (Apache-2.0; Zhao vd., IEEE T-ITS 2022): yazarların train/val/test ayrımı aynen.
    DUT test (2.200 resim) yalnız DEĞERLENDİRME için ayrı küme `dut_test`; eğitime girmez.
  * Mendeley "Drone Dataset: Amateur UAV Detection" (CC BY 4.0, doi 10.17632/zcsj2g2m4c.4): 4.014 resim,
    YouTube/Google kaynaklı, ortanca kutu ~100 px. Ardışık numaralar aynı videodan olabileceği için 100'lük
    bloklar halinde ayrılır: blok % 10 == 9 → val, diğerleri → train (komşu kareler aynı kümede kalır).
v1'in test ve fa_test kümeleri değişmez → v1 ve v3 aynı eski testte de karşılaştırılır.

  python hazirla_v3.py
"""
import collections
import concurrent.futures as cf
import io
import os
import re
import zipfile

import cv2
import numpy as np

import hazirla as h

V1 = os.path.join(h.KOK, "yolo")
V3 = os.path.join(h.KOK, "yolo_v3")
HAM = os.path.join(h.KOK, "ham_v3")
MENDELEY = os.path.join(HAM, "mendeley", "zcsj2g2m4c-4.zip")
MEN_IC = "Drone Dataset Amateur Unmanned Air Vehicle Detection/Database1.zip"
KUMELER = ("train", "val", "test", "fa_test", "dut_test")


def coz(veri):
    if not veri:
        return None                                      # boş dosya (Mendeley'de var)
    return cv2.imdecode(np.frombuffer(veri, np.uint8), cv2.IMREAD_COLOR)


def is_dut(arg):
    kume_dut, ad, jpg, xml = arg
    img = coz(jpg)
    if img is None:
        return None
    H, W = img.shape[:2]
    satirlar = []
    for a, b, c, d in re.findall(r"<xmin>([\d.]+)</xmin>\s*<ymin>([\d.]+)</ymin>\s*<xmax>([\d.]+)</xmax>"
                                 r"\s*<ymax>([\d.]+)</ymax>", xml):
        x0, y0, x1, y1 = float(a), float(b), float(c), float(d)
        s = h.yolo_satir(x0, y0, x1 - x0, y1 - y0, W, H)
        if s:
            satirlar.append(s)
    kume = {"train": "train", "val": "val", "test": "dut_test"}[kume_dut]
    ip, n = h.yaz(V3, kume, "dut", kume_dut, int(ad), h.gri_kucult(img), satirlar)
    return kume, ip, n


def is_men(arg):
    no, jpg, txt = arg
    img = coz(jpg)
    if img is None:
        return None
    satirlar = []
    for s in txt.splitlines():
        p = s.split()
        if len(p) == 5:
            xc, yc, w, hh = (float(v) for v in p[1:])
            if w > 0 and hh > 0:
                satirlar.append(f"0 {xc:.6f} {yc:.6f} {w:.6f} {hh:.6f}")
    if not satirlar:
        return "bos"     # etiketsiz Mendeley resimlerinin bir kısmında etiketlenmemiş drone var (gözle görüldü)
    kume = "val" if (no // 100) % 10 == 9 else "train"
    ip, n = h.yaz(V3, kume, "men", "img", no, h.gri_kucult(img), satirlar)
    return kume, ip, n


def main():
    for t in ("images", "labels"):
        for k in KUMELER:
            os.makedirs(os.path.join(V3, t, k), exist_ok=True)
    listeler = collections.defaultdict(list)
    sayac = collections.Counter()
    # 1) v1'in bütün kareleri (hardlink)
    for kume in ("train", "val", "test", "fa_test"):
        for y in open(os.path.join(V1, kume + ".txt"), encoding="utf-8").read().split("\n"):
            if not y:
                continue
            ad = os.path.basename(y)[:-4]
            for t, uz in (("images", ".jpg"), ("labels", ".txt")):
                hed = os.path.join(V3, t, kume, ad + uz)
                if not os.path.exists(hed):
                    os.link(os.path.join(V1, t, kume, ad + uz), hed)
            listeler[kume].append(os.path.join(V3, "images", kume, ad + ".jpg"))
    print({k: len(v) for k, v in listeler.items()}, "v1'den bağlandı", flush=True)

    # 2) DUT
    isler = []
    for kd in ("train", "val", "test"):
        z = zipfile.ZipFile(os.path.join(HAM, "dut", kd, kd + ".zip"))
        adlar = set(z.namelist())
        for n in sorted(adlar):
            if n.lower().endswith(".jpg"):
                ad = os.path.basename(n)[:-4]
                xml = [x for x in (n[:-4] + ".xml", n.replace("/img/", "/xml/")[:-4] + ".xml") if x in adlar]
                xml_m = z.read(xml[0]).decode("utf-8", "replace") if xml else ""
                isler.append((kd, ad, z.read(n), xml_m))
                sayac[("dut", kd, "xml yok")] += not xml
    # 3) Mendeley
    dz = zipfile.ZipFile(io.BytesIO(zipfile.ZipFile(MENDELEY).read(MEN_IC)))
    adlar = set(dz.namelist())
    men = []
    for n in sorted(adlar):
        if n.lower().endswith((".jpeg", ".jpg")):
            kok = n.rsplit(".", 1)[0]
            txt = dz.read(kok + ".txt").decode("utf-8", "replace") if kok + ".txt" in adlar else ""
            ad = os.path.basename(kok)                   # "123" ya da "name123" (iki ayrı numara dizisi)
            no = int(re.sub(r"\D", "", ad)) + (100000 if ad.startswith("name") else 0)
            men.append((no, dz.read(n), txt))
    print(f"DUT {len(isler)} resim, Mendeley {len(men)} resim; yazılıyor", flush=True)

    with cf.ThreadPoolExecutor(8) as ex:
        for kaynak, sonuc in [("dut", ex.map(is_dut, isler)), ("men", ex.map(is_men, men))]:
            for r in sonuc:
                if r is None or r == "bos":
                    sayac[(kaynak, "okunamadı" if r is None else "etiketsiz, atlandı", "")] += 1
                    continue
                kume, ip, n = r
                listeler[kume].append(ip)
                sayac[(kaynak, kume, "resim")] += 1
                sayac[(kaynak, kume, "kutu")] += n
                sayac[(kaynak, kume, "drone'suz")] += n == 0

    for kume, y in listeler.items():
        open(os.path.join(V3, kume + ".txt"), "w", encoding="utf-8").write("\n".join(sorted(y)) + "\n")
    open(os.path.join(V3, "data.yaml"), "w", encoding="utf-8").write(
        f"path: {V3}\ntrain: train.txt\nval: val.txt\ntest: test.txt\nnames:\n  0: drone\n")
    ozet = [f"{k}: {len(v)} kare" for k, v in sorted(listeler.items())]
    ozet += [f"{a} {b} {c}: {d}" for (a, b, c), d in sorted(sayac.items())]
    open(os.path.join(V3, "ozet.txt"), "w", encoding="utf-8").write("\n".join(ozet) + "\n")
    print("\n".join(ozet))


if __name__ == "__main__":
    main()
