"""BEY-STAR · prova · satranç tahtası PDF'i üretir (gerçek boyut, %100 basılacak).

10 x 7 kare -> 9 x 6 İÇ köşe (biri tek biri çift: tahtanın yönü L ve R'de karışmaz).
  A3 yatay: kare 35 mm (tahta 350 x 245 mm). 3 m'de bir kare ~17 px.
  A4 yatay: kare 25 mm (tahta 250 x 175 mm). 3 m'de bir kare ~12 px; stereo için A3 tercih edilir.

Kullanım:
  python satranc_tahtasi.py          # satranc_A3_9x6_35mm.pdf ve satranc_A4_9x6_25mm.pdf

Basınca bir kare kenarını kumpasla 5 yerden ölçüp ortalamayı --kare olarak kullan; yazıcının ölçeğine güvenme.
"""
import numpy as np
from PIL import Image, ImageDraw

DPI = 300
KAGIT = {"A3": (420, 297), "A4": (297, 210)}     # yatay, mm
KARE = {"A3": 35, "A4": 25}
NX, NY = 10, 7                                  # kare sayısı


def uret(kagit):
    mm = DPI / 25.4
    gw, gh = (round(v * mm) for v in KAGIT[kagit])
    img = Image.new("L", (gw, gh), 255)
    d = ImageDraw.Draw(img)
    s = KARE[kagit] * mm
    x0, y0 = (gw - NX * s) / 2, (gh - NY * s) / 2
    for j in range(NY):
        for i in range(NX):
            if (i + j) % 2 == 0:
                d.rectangle([round(x0 + i * s), round(y0 + j * s), round(x0 + (i + 1) * s) - 1,
                             round(y0 + (j + 1) * s) - 1], fill=0)
    d.text((round(x0), round(y0 + NY * s + 0.4 * s)),
           f"BEY-STAR  {NX - 1}x{NY - 1} ic kose  kare {KARE[kagit]} mm  -  %100 / gercek boyut bas, kumpasla olc",
           fill=0)
    ad = f"satranc_{kagit}_{NX - 1}x{NY - 1}_{KARE[kagit]}mm.pdf"
    img.save(ad, resolution=DPI)
    print(f"{ad}: {KAGIT[kagit][0]}x{KAGIT[kagit][1]} mm, kare {KARE[kagit]} mm")


if __name__ == "__main__":
    for k in KAGIT:
        uret(k)
