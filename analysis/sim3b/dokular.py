"""Sahne dokularını (PNG) kodla üretir: dokular/ klasörüne. Dışarıdan dosya gerekmez.

  zemin.png   açık gri PVC karo (karo başına ~60 cm, derz çizgileri, ince benek)
  duvar.png   sıva (yumuşak gürültü)
  ahsap.png   masa üstü için ahşap damar
  karbon.png  PETG-CF parçalar için karbon fiber örgü (2×2 twill)
  firca.png   fırçalanmış alüminyum (yatay ince çizgiler)
Dokular gri tonludur; rengi geom'un rgba'sı verir (MuJoCo dokuyu renkle çarpar).

Çalıştırma:  python dokular.py   (ilk kurulumda bir kez; istasyon.py ve sinif.py bu dosyaları okur)
"""
from pathlib import Path

import cv2
import numpy as np

KLASOR = Path(__file__).parent / "dokular"
rng = np.random.default_rng(4)


def _gurultu(n, olcek, oktav=4):
    """Yumuşak (değer) gürültü, 0–1."""
    out = np.zeros((n, n), np.float32)
    for o in range(oktav):
        k = max(2, int(n / (olcek / 2 ** o)))
        g = rng.random((k, k)).astype(np.float32)
        out += cv2.resize(g, (n, n), interpolation=cv2.INTER_CUBIC) / 2 ** o
    out -= out.min(); return out / out.max()


def zemin(n=1024):
    """2×2 karo; doku 1,2 m'ye karşılık gelir."""
    a = 0.93 + 0.05 * _gurultu(n, 300) + 0.03 * (rng.random((n, n)) - 0.5)
    benek = rng.random((n, n)) < 0.004
    a[benek] *= 0.82
    karo = n // 2
    for i in range(3):                                   # derzler
        for d in range(-2, 3):
            j = (i * karo + d) % n
            a[j, :] *= 0.80; a[:, j] *= 0.80
    for ky in range(2):                                  # karolar arasında hafif ton farkı
        for kx in range(2):
            a[ky * karo:(ky + 1) * karo, kx * karo:(kx + 1) * karo] *= 1 + 0.025 * (rng.random() - 0.5)
    return a


def duvar(n=512):
    return 0.95 + 0.05 * _gurultu(n, 120) - 0.02 * rng.random((n, n))


def ahsap(n=1024):
    y, x = np.mgrid[0:n, 0:n].astype(np.float32)
    bozulma = 25 * _gurultu(n, 400, 3)
    halka = np.sin((y + bozulma) / n * 2 * np.pi * 22) * 0.5 + 0.5
    return 0.84 + 0.10 * halka ** 3 + 0.05 * _gurultu(n, 60)


def karbon(n=256):
    y, x = np.mgrid[0:n, 0:n]
    h = 32                                               # örgü hücresi
    yon = (((x // h) + (y // h)) % 2).astype(np.float32)
    ince = np.where(yon == 0, np.sin(x / h * np.pi * 6), np.sin(y / h * np.pi * 6)) * 0.5 + 0.5
    return 0.80 + 0.10 * yon + 0.08 * ince


def firca(n=512):
    satir = rng.random((n, 1)).astype(np.float32)
    a = np.repeat(satir, n, axis=1)
    a = cv2.GaussianBlur(a, (0, 0), sigmaX=40, sigmaY=0.6)
    return 0.82 + 0.18 * (a - a.min()) / (a.max() - a.min())


def uret(zorla=False):
    KLASOR.mkdir(exist_ok=True)
    for ad, f in (("zemin", zemin), ("duvar", duvar), ("ahsap", ahsap), ("karbon", karbon), ("firca", firca)):
        yol = KLASOR / f"{ad}.png"
        if zorla or not yol.exists():
            g = np.clip(f() * 255, 0, 255).astype(np.uint8)
            cv2.imwrite(str(yol), cv2.cvtColor(g, cv2.COLOR_GRAY2BGR))
    return KLASOR


if __name__ == "__main__":
    print("dokular:", uret(zorla=True))
