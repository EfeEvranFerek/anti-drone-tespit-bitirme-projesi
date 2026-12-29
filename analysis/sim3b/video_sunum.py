"""Sunum videosu: önce istasyonları gezen kamera, sonra takibin kameraların gözünden anlatımı.

Gerçek simülasyon kayıtlarından yeniden oynatılır (yeni fizik hesabı yapılmaz):
  drone konumu          kayitlar/drone_<senaryo>.csv
  gimbal açıları        kayitlar/takip_<senaryo>.npz (1 kHz, gerçek eksen açıları)
  tespit ve mod         kayitlar/takip_<senaryo>.npz (60 Hz kare kayıtları)
  ölçülen konum         kayitlar/ucgenleme_<senaryo>.csv
Bölüm 1 (~22 s): genel görünüm → 1. istasyon → gimbal yakın çekim → elektronik → dizüstü → 2. istasyon.
Bölüm 2: solda genel görünüm + bakış ışınları, sağda iki kameranın gözü, altta canlı bilgi ve hata grafiği.
         İlk 1,5 s (arama → kilitlenme) dörtte bir hızda.

Çalıştırma:  python video_sunum.py [senaryo]      → kayitlar/sunum_<senaryo>.mp4 (1920×1080, 30 fps)
"""
import math
import sys
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from gimbal_takip import CX, CY, EKSENLER
from istasyon import SEHPA_H, TILT_YUKSEKLIK
from sinif import ISTASYONLAR, MASA, kur

KLASOR = Path(__file__).parent
KAYIT = KLASOR / "kayitlar"
FPS = 30
W, H = 1920, 1080
ZG = (SEHPA_H + TILT_YUKSEKLIK) / 1000
(X1, Y1), (X2, Y2) = ISTASYONLAR["ist1"], ISTASYONLAR["ist2"]
YAZI = "C:/Windows/Fonts/arial.ttf"
KALIN = "C:/Windows/Fonts/arialbd.ttf"


def font(boy, kalin=False):
    try:
        return ImageFont.truetype(KALIN if kalin else YAZI, boy)
    except OSError:
        return ImageFont.load_default()


# ---------------------------------------------------------------- kayıtlar
class Kayit:
    def __init__(self, senaryo):
        d = np.loadtxt(KAYIT / f"drone_{senaryo}.csv", delimiter=",", skiprows=1)
        self.dt, self.dp, self.dq = d[:, 0], d[:, 1:4], d[:, 7:11]
        z = np.load(KAYIT / f"takip_{senaryo}.npz")
        self.h = z["hizli"]; self.k = z["kare"]
        u = np.loadtxt(KAYIT / f"ucgenleme_{senaryo}.csv", delimiter=",", skiprows=1)
        self.ut, self.ug, self.uk = u[:, 0], u[:, 1:4], u[:, 4:7]
        self.sure = min(self.dt[-1], self.h[-1, 0])

    def drone(self, t):
        p = np.array([np.interp(t, self.dt, self.dp[:, i]) for i in range(3)])
        q = np.array([np.interp(t, self.dt, self.dq[:, i]) for i in range(4)])
        return p, q / np.linalg.norm(q)

    def gimbal(self, t):
        return np.array([np.interp(t, self.h[:, 0], self.h[:, 1 + j]) for j in range(4)])

    def kare(self, t, n):
        r = self.k[self.k[:, 1] == n]
        i = np.searchsorted(r[:, 0], t) - 1
        return r[max(i, 0)] if len(r) else None

    def olcum(self, t):
        if len(self.ut) == 0 or t < self.ut[0]:
            return None
        i = min(np.searchsorted(self.ut, t), len(self.ut) - 1)
        return self.ug[i], self.uk[i]


# ---------------------------------------------------------------- kamera yolu (bölüm 1)
# (video zamanı, bakılan nokta, uzaklık, azimut, yükseklik açısı, yazı)
YOL = [
    (0.0, (-5.5, 0, 1.2), 12.0, 35, -28, None),
    (3.0, (-5.5, 0, 1.2), 12.0, 35, -28, "Sınıf 20 × 10 × 5 m · iki istasyon, 5 m baz · hedef: drone"),
    (6.5, (X1 - 0.1, Y1, 0.9), 2.8, 140, -10, "1. istasyon: Bosch BT 160 sehpa üstünde pan–tilt gimbal"),
    (9.5, (X1, Y1, ZG - 0.05), 0.55, 150, -15,
     "Gimbal: 2× NEMA 17 + TMC2209, GT2 20/60 kayış (1:3), 608ZZ rulmanlar, eksenlerde AS5600"),
    (12.0, (X1 + 0.02, Y1 + 0.01, ZG), 0.36, 200, -4,
     "Kamera: Arducam B0332 (OV9281 mono, global shutter) + 8 mm lens · 1280×800, 60 Hz tetik"),
    (15.0, (X1 - 0.3, Y1, 0.9), 1.4, 15, -8,
     "Arka bacak: elektronik kutusu (NUCLEO-F446RE, 2× TMC2209), acil stop, 2 A sigorta"),
    (18.0, (MASA[0], MASA[1], 0.8), 1.8, 200, -28, "Dizüstü: görüntü işleme, takip komutları ve üçgenleme"),
    (21.0, (X2, Y2, ZG - 0.05), 0.6, 210, -15, "2. istasyon · iki kameraya aynı anda tetik (Cat6 + 2N2222)"),
    (24.0, (-4.5, 0, 1.5), 8.0, 0, -12, "İki istasyon drone'u kendi başına arıyor, buluyor ve izliyor"),
]
BOLUM1_SURE = YOL[-1][0] + 1.0
SIM_BASLA = 3.0          # bölüm 1'de simülasyon zamanı video 3. saniyede başlar


def _yumusak(s):
    return s * s * (3 - 2 * s)


def yol_kamerasi(tv):
    for a, b in zip(YOL[:-1], YOL[1:]):
        if tv <= b[0]:
            s = _yumusak(np.clip((tv - a[0]) / (b[0] - a[0]), 0, 1))
            daz = (b[3] - a[3] + 180) % 360 - 180
            return (np.array(a[1]) + s * (np.array(b[1]) - np.array(a[1])),
                    a[2] * (b[2] / a[2]) ** s, a[3] + s * daz, a[4] + s * (b[4] - a[4]), b[5] if s > 0.3 else a[5])
    b = YOL[-1]
    return np.array(b[1]), b[2], b[3], b[4], b[5]


# ---------------------------------------------------------------- sahne
class Sahne:
    def __init__(self):
        kur()
        self.m = mujoco.MjModel.from_xml_path(str(KLASOR / "sahne.xml"))
        self.d = mujoco.MjData(self.m)
        self.jq = self.m.jnt_qposadr[self.m.joint("drone").id]
        self.qadr = [self.m.jnt_qposadr[self.m.joint(f"{a}_{e}").id] for a, e in EKSENLER]
        self.opt = mujoco.MjvOption(); self.opt.geomgroup[3] = 0
        self.buyuk = mujoco.Renderer(self.m, H, W)
        self.genel = mujoco.Renderer(self.m, 720, 1280)
        self.goz = mujoco.Renderer(self.m, 400, 640)

    def kur_durum(self, kayit, t):
        p, q = kayit.drone(t)
        self.d.qpos[self.jq:self.jq + 3] = p; self.d.qpos[self.jq + 3:self.jq + 7] = q
        self.d.qpos[self.qadr] = kayit.gimbal(t)
        mujoco.mj_forward(self.m, self.d)
        return p

    def serbest(self, r, bak, uz, az, el, isinlar=()):
        kam = mujoco.MjvCamera()
        kam.lookat[:] = bak; kam.distance, kam.azimuth, kam.elevation = uz, az, el
        r.update_scene(self.d, kam, scene_option=self.opt)
        for a, b in isinlar:   # bakış ışınları
            sc = r.scene
            if sc.ngeom >= sc.maxgeom:
                break
            g = sc.geoms[sc.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9),
                                np.array([1.0, 0.85, 0.1, 0.9], np.float32))
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.006, np.array(a, float), np.array(b, float))
            sc.ngeom += 1
        return r.render()

    def kamera_gozu(self, ad):
        self.goz.update_scene(self.d, f"{ad}_kamera")
        rgb = self.goz.render().astype(float)
        g = (rgb @ [0.299, 0.587, 0.114]).astype(np.uint8)
        return np.stack([g] * 3, -1)

    def kamera_konumu(self, ad):
        return self.d.cam_xpos[self.m.camera(f"{ad}_kamera").id].copy()


# ---------------------------------------------------------------- çizim yardımcıları
def alt_yazi(img, metin, ust=None):
    im = Image.fromarray(img); dr = ImageDraw.Draw(im, "RGBA")
    if ust:
        dr.rectangle((0, 0, W, 64), fill=(15, 20, 30, 190))
        dr.text((32, 14), ust, font=font(30, True), fill=(255, 255, 255))
    if metin:
        f = font(34)
        w = dr.textlength(metin, font=f)
        dr.rounded_rectangle(((W - w) / 2 - 24, H - 110, (W + w) / 2 + 24, H - 50), 12, fill=(15, 20, 30, 200))
        dr.text(((W - w) / 2, H - 103), metin, font=f, fill=(255, 255, 255))
    return np.asarray(im)


def baslik_karti(img, alfa):
    im = Image.fromarray(img); dr = ImageDraw.Draw(im, "RGBA")
    dr.rectangle((0, 0, W, H), fill=(10, 14, 22, int(170 * alfa)))
    a = int(255 * alfa)
    for y, (s, boy, k) in zip((380, 470, 560), (("BEY-STAR", 96, True),
                                                ("Silent Tracking And Ranging", 44, False),
                                                ("İki kameralı pasif drone tespit, takip ve konumlandırma — simülasyon", 32, False))):
        f = font(boy, k); w = dr.textlength(s, font=f)
        dr.text(((W - w) / 2, y), s, font=f, fill=(255, 255, 255, a))
    return np.asarray(im)


def goz_isaretle(img, satir, ad):
    im = Image.fromarray(img); dr = ImageDraw.Draw(im, "RGBA")
    cx, cy = 320, 200
    dr.line((cx - 16, cy, cx + 16, cy), fill=(40, 220, 60), width=2)
    dr.line((cx, cy - 16, cx, cy + 16), fill=(40, 220, 60), width=2)
    mod = "ARAMA"
    if satir is not None:
        mod = "TAKİP" if satir[13] == 1 else "ARAMA"
        if not np.isnan(satir[2]):
            u, v = satir[2] / 2, satir[3] / 2
            dr.ellipse((u - 16, v - 16, u + 16, v + 16), outline=(235, 50, 50), width=3)
            du, dv = satir[2] - CX, satir[3] - CY
            dr.rectangle((0, 362, 640, 400), fill=(15, 20, 30, 170))
            dr.text((12, 368), f"tespit: merkezden Δu {du:+.1f} px, Δv {dv:+.1f} px", font=font(20),
                    fill=(255, 255, 255))
    dr.rectangle((0, 0, 640, 40), fill=(15, 20, 30, 170))
    dr.text((12, 7), f"{ad} kamerası  ·  {mod}", font=font(24, True),
            fill=(80, 230, 90) if mod == "TAKİP" else (255, 170, 40))
    return np.asarray(im)


def bilgi_paneli(kayit, t, gecmis):
    im = Image.new("RGB", (1280, 360), (18, 22, 30)); dr = ImageDraw.Draw(im)
    f, fk = font(24), font(26, True)
    dr.text((30, 18), f"t = {t:5.2f} s", font=fk, fill=(255, 255, 255))
    y = 62
    for n, ad in enumerate(ISTASYONLAR):
        q = kayit.gimbal(t)[2 * n:2 * n + 2]
        p, _ = kayit.drone(t)
        uz = math.dist((*ISTASYONLAR[ad], ZG), p)
        dr.text((30, y), f"{ad}: pan {math.degrees(q[0]):+6.2f}°  tilt {math.degrees(-q[1]):+6.2f}° (yukarı)  "
                         f"drone'a {uz:4.2f} m", font=f, fill=(210, 215, 225))
        y += 36
    o = kayit.olcum(t)
    if o is not None:
        g, k = o; e = 1000 * np.linalg.norm(k - g)
        dr.text((30, y + 8), f"gerçek  x {g[0]:+.3f}  y {g[1]:+.3f}  z {g[2]:.3f} m", font=f, fill=(150, 200, 255))
        dr.text((30, y + 44), f"ölçülen x {k[0]:+.3f}  y {k[1]:+.3f}  z {k[2]:.3f} m", font=f, fill=(255, 210, 120))
        dr.text((30, y + 84), f"3B konum hatası: {e:5.1f} mm", font=fk, fill=(255, 255, 255))
        gecmis.append((t, e))
    # hata grafiği
    x0, y0, gw, gh = 700, 40, 550, 290
    dr.rectangle((x0, y0, x0 + gw, y0 + gh), outline=(90, 95, 110))
    dr.text((x0 + 10, y0 + 6), "3B konum hatası (mm), son 20 s", font=font(20), fill=(200, 200, 210))
    ust = 40.0
    for v in (10, 20, 30):
        yy = y0 + gh - v / ust * gh
        dr.line((x0, yy, x0 + gw, yy), fill=(45, 50, 60)); dr.text((x0 - 36, yy - 12), f"{v}", font=font(18), fill=(150, 150, 160))
    noktalar = [(x0 + gw - (t - ti) / 20 * gw, y0 + gh - min(ei, ust) / ust * gh) for ti, ei in gecmis if t - ti <= 20]
    if len(noktalar) > 1:
        dr.line(noktalar, fill=(255, 190, 60), width=2)
    return np.asarray(im)


def sag_panel():
    im = Image.new("RGB", (640, 280), (18, 22, 30)); dr = ImageDraw.Draw(im)
    satirlar = [("Nasıl ölçülüyor?", True),
                ("• NUCLEO iki kameraya aynı anda tetik verir (60 Hz)", False),
                ("• yeşil artı: görüntü merkezi, kırmızı daire: tespit", False),
                ("• yön = enkoder açısı (AS5600) + tespit pikseli", False),
                ("• konum = iki bakış ışınının kesiştiği nokta", False),
                ("• gimbal drone'u görüntünün ortasında tutar", False)]
    y = 18
    for s, k in satirlar:
        dr.text((22, y), s, font=font(26 if k else 21, k), fill=(255, 255, 255) if k else (205, 210, 220))
        y += 44 if k else 38
    return np.asarray(im)


# ---------------------------------------------------------------- ana
def deneme(senaryo="sekiz"):
    """Bölüm 1'den ve 2'den birkaç kare (kadraj kontrolü) → kayitlar/sunum_deneme_*.png"""
    kayit = Kayit(senaryo); sahne = Sahne()
    for tv in (1.0, 6.5, 9.5, 12.0, 15.0, 18.0, 21.0, 24.0):
        sahne.kur_durum(kayit, max(0.0, tv - SIM_BASLA))
        bak, uz, az, el, yazi = yol_kamerasi(tv)
        img = sahne.serbest(sahne.buyuk, bak, uz, az, el)
        img = baslik_karti(img, 1.0) if tv < 3 else alt_yazi(img, yazi, "1 · İstasyonlar")
        Image.fromarray(img).save(KAYIT / f"sunum_deneme_1_{tv:04.1f}.png")


def main(senaryo="sekiz"):
    kayit = Kayit(senaryo)
    sahne = Sahne()
    yaz = imageio.get_writer(KAYIT / f"sunum_{senaryo}.mp4", fps=FPS, codec="libx264", quality=8,
                             macro_block_size=8)
    # bölüm 1: istasyonlar
    n1 = int(BOLUM1_SURE * FPS)
    for i in range(n1):
        tv = i / FPS
        ts = max(0.0, tv - SIM_BASLA)
        sahne.kur_durum(kayit, ts)
        bak, uz, az, el, yazi = yol_kamerasi(tv)
        img = sahne.serbest(sahne.buyuk, bak, uz, az, el)
        if tv < 3.0:
            img = baslik_karti(img, 1.0 if tv < 2.2 else (3.0 - tv) / 0.8)
        else:
            img = alt_yazi(img, yazi, "1 · İstasyonlar")
        yaz.append_data(img)
        if i % 60 == 0:
            print(f"bölüm 1: {tv:5.1f} / {BOLUM1_SURE:.0f} s", flush=True)

    # bölüm 2: takip (ilk 1,5 s dörtte bir hızda)
    gecmis = []
    zamanlar = list(np.arange(0, 1.5, 0.25 / FPS)) + list(np.arange(1.5, kayit.sure, 1 / FPS))
    mid = np.array([(X1 + X2) / 2, (Y1 + Y2) / 2, 1.4])
    sag = sag_panel()
    for i, t in enumerate(zamanlar):
        p = sahne.kur_durum(kayit, t)
        isin = []
        for n, ad in enumerate(ISTASYONLAR):
            s = kayit.kare(t, n)
            if s is not None and s[13] == 1:
                isin.append((sahne.kamera_konumu(ad), p))
        genel = sahne.serbest(sahne.genel, 0.55 * mid + 0.45 * p + [0.4, 0, 0], 12.5, 50, -33, isin)
        tuval = np.zeros((H, W, 3), np.uint8)
        tuval[:720, :1280] = genel
        for n, ad in enumerate(ISTASYONLAR):
            tuval[400 * n:400 * (n + 1), 1280:] = goz_isaretle(sahne.kamera_gozu(ad), kayit.kare(t, n), ad)
        tuval[720:, :1280] = bilgi_paneli(kayit, t, gecmis)
        tuval[800:, 1280:] = sag
        im = Image.fromarray(tuval); dr = ImageDraw.Draw(im, "RGBA")
        dr.rectangle((0, 0, 1280, 52), fill=(15, 20, 30, 170))
        hiz = "  ·  ¼ hız: arama ve kilitlenme" if t < 1.5 else ""
        dr.text((24, 10), f"2 · Takip — genel görünüm, sarı: kameradan drone'a bakış ışınları{hiz}",
                font=font(26, True), fill=(255, 255, 255))
        yaz.append_data(np.asarray(im))
        if i % 150 == 0:
            print(f"bölüm 2: t = {t:5.1f} / {kayit.sure:.0f} s", flush=True)
    yaz.close()
    print("kaydedildi:", KAYIT / f"sunum_{senaryo}.mp4")


if __name__ == "__main__":
    if "--deneme" in sys.argv:
        deneme(*[a for a in sys.argv[1:] if not a.startswith("--")][:1])
    else:
        main(*sys.argv[1:2])
