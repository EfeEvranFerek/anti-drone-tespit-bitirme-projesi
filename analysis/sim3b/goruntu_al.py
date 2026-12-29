"""sahne.xml'den güncel görüntü seti (goruntuler/): sistem, istasyon, gimbal, kamera, elektronik, bilgisayar,
drone ve iki istasyon kamerasının gözü. Klasördeki eski PNG'ler silinip yeniden üretilir.

Gimbal'lar drone'a nişanlı (sinif.DRONE_BASLANGIC). Dışarıdan bakan görünümlerde yakın duvar, sağ duvar
ve tavan gizlenir (geom grubu 3); kamera gözü görüntülerinde hepsi görünür.

Çalıştırma:  python goruntu_al.py
"""
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from istasyon import SEHPA_H, TILT_YUKSEKLIK
from sinif import DRONE_BASLANGIC, ISTASYONLAR, MASA, kur, nisan

KLASOR = Path(__file__).parent
CIKTI = KLASOR / "goruntuler"
W, H = 1440, 900

X1, Y1 = ISTASYONLAR["ist1"]
ZG = (SEHPA_H + TILT_YUKSEKLIK) / 1000      # tilt ekseni yüksekliği
D = np.array(DRONE_BASLANGIC)

# ad: (bakılan nokta, uzaklık, azimut, yükseklik açısı) — azimut 0: +x'e bakar, 90: +y'ye bakar
GORUNUMLER = {
    "01_sistem_genel":        ((-5.5, 0, 1.2), 11.5, 35, -28),
    "02_sistem_arkadan":      ((-4.5, 0, 1.4), 8.0, 0, -12),
    "03_istasyonlar_ve_masa": ((-8.6, 0, 0.7), 5.2, 160, -22),
    "04_istasyon_uzak":       ((X1 - 0.1, Y1, 0.8), 2.7, 140, -10),
    "05_istasyon_arkadan":    ((X1 - 0.2, Y1, 0.85), 2.3, 20, -8),
    "06_gimbal_on":           ((X1, Y1, ZG - 0.06), 0.48, 150, -16),
    "07_gimbal_arka":         ((X1 - 0.02, Y1, ZG - 0.07), 0.48, 320, -14),
    "08_gimbal_yan":          ((X1, Y1, ZG - 0.05), 0.45, 75, -8),
    "09_kayis_enkoder_pan":   ((X1 - 0.03, Y1, SEHPA_H / 1000 + 0.06), 0.30, 25, -22),
    "10_kamera_yakin":        ((X1 + 0.01, Y1, ZG), 0.20, 170, -6),
    "11_elektronik_bacak":    ((X1 - 0.30, Y1, 0.85), 1.30, 0, -8),
    "12_elektronik_kutu":     ((X1 - 0.36, Y1, 0.80), 0.42, -30, -12),
    "13_acil_stop":           ((X1 - 0.19, Y1, 1.03), 0.34, 15, -14),
    "14_guc_adaptor_sigorta": ((X1 - 0.55, Y1 + 0.05, 0.2), 1.1, 100, -28),
    "15_bilgisayar":          ((MASA[0], MASA[1], 0.82), 1.5, 200, -30),
    "16_drone":               (tuple(D), 0.75, 120, -22),
}


def main():
    kur()
    model = mujoco.MjModel.from_xml_path(str(KLASOR / "sahne.xml"))
    data = mujoco.MjData(model)
    for ad, xy in ISTASYONLAR.items():
        pan, tilt = nisan(xy, D)
        data.qpos[model.joint(f"{ad}_pan").qposadr[0]] = np.radians(pan)
        data.qpos[model.joint(f"{ad}_tilt").qposadr[0]] = np.radians(tilt)
    mujoco.mj_forward(model, data)

    CIKTI.mkdir(exist_ok=True)
    for eski in CIKTI.glob("*.png"):
        eski.unlink()

    dis = mujoco.MjvOption()
    dis.geomgroup[3] = 0
    with mujoco.Renderer(model, H, W) as r:
        for ad, (bak, uz, az, el) in GORUNUMLER.items():
            kam = mujoco.MjvCamera()
            kam.lookat[:] = bak
            kam.distance, kam.azimuth, kam.elevation = uz, az, el
            r.update_scene(data, kam, scene_option=dis)
            Image.fromarray(r.render()).save(CIKTI / f"{ad}.png")
            print("kaydedildi", ad)

    # istasyon kameralarının gözü: OV9281 1280×800, mono
    with mujoco.Renderer(model, 800, 1280) as r:
        for n, ad in enumerate(ISTASYONLAR):
            r.update_scene(data, f"{ad}_kamera")
            gri = (r.render().astype(float) @ [0.299, 0.587, 0.114]).astype(np.uint8)
            Image.fromarray(gri).save(CIKTI / f"{17 + n}_{ad}_kamera_gozu.png")
            print("kaydedildi", f"{17 + n}_{ad}_kamera_gozu")


if __name__ == "__main__":
    main()
