"""Sunum için 3B şov: "Bir istasyonun içi" (~13 s, 1920×1080).

Akış:
  (0,0– 3,0  eski açılış: drone'a kilitlenme. 4 Kasım'da çıkarıldı; kilitlenme ucgen.mp4'te anlatılıyor.
             Video BASLA = 3,0 s'den başlar, aşağıdaki zamanlar iç zaman çizelgesidir.)
  3,0– 5,0  istasyonun önünden başlayıp gimbale dalış (alan derinliği)
  5,0– 8,4  gimbal havada parçalarına ayrılır; her parça ayrılırken parlar, etiketi gelir
  8,4–10,4  ayrık hâlde yavaş dönüş; etiketler parçaları izler
 10,4–11,4  parçalar yerine oturur
 11,4–13,4  gimbal dönüp izleyiciye bakar, lenste parıltı → "Her istasyon bir göz."

Parçaları ayırmak için mj_forward'dan sonra d.geom_xpos kaydırılır (yalnız çizim; fizik değişmez).
PowerPoint 2021'in 3B Morph'u bu bilgisayarda bozuk çizdiği için geçişler video olarak üretiliyor.

Çalıştırma (sim3b içinde):
  python video_patlama.py --deneme   → kayitlar/patlama_deneme_*.png (birkaç kare)
  python video_patlama.py            → kayitlar/patlama.mp4
"""
import math
import sys

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from video_calisma import izdusum
from video_sunum import FPS, H, KAYIT, W, X1, Y1, ZG, Kayit, font
from video_tanitim import VURGU, TanitimSahnesi, alan_derinligi, parlat, yumusak

SON = 13.4
BASLA = 3.0                          # videonun ilk karesi (iç zaman); öncesi çizilmez
DRONE_T = 30.0                       # 'uzak' uçuşunda drone'un istasyonun önünde olduğu an (s)
GIMBAL = np.array([X1, Y1, ZG - 0.07])

# ---------------------------------------------------------------- parça grupları
TILT_MOTOR = ("motor_tilt", "k20_tilt", "kayis_tilt", "braket")
PAN_MOTOR = ("motor_pan", "k20_pan", "kayis_pan")
# ad: (patlama yönü pan çerçevesinde [x, y, z] m, başlangıç s, etiket)
GRUPLAR = {
    "kamera": ((0.0, 0.0, 0.20), 5.0, ("Kalem 1 · 37", "Arducam B0332 + 8 mm lens",
                                       "OV9281 global shutter · 0,0215°/piksel")),
    "catal": ((0.0, 0.0, 0.10), 5.45, ("Kalem 9 · 10 · 11–13", "PETG-CF çatal + 608ZZ rulman",
                                       "eksen iki rulman arasında, boşluksuz")),
    "tilt_motor": ((0.0, 0.13, 0.10), 5.9, ("Kalem 4 · 7 · 8", "Tilt: NEMA 17 + GT2 kayış",
                                            "1:3 redüksiyon · 3 kat çözünürlük ve tork")),
    "pan_motor": ((0.0, -0.14, -0.02), 6.35, ("Kalem 4 · 7 · 8", "Pan: NEMA 17 + GT2 kayış",
                                              "1:3 redüksiyon · TMC2209 ile sessiz")),
    "enkoder": ((0.0, 0.0, 0.0), 6.8, ("Kalem 6", "AS5600 manyetik enkoder",
                                       "eksenin gerçek açısı · 12 bit · 0,09°")),
}
PATLA_S = 0.75                       # bir parçanın ayrılma süresi
TOPLA_0, TOPLA_1 = 10.4, 11.4


def grup_adi(ad, govde):
    if not ad.startswith("ist1_"):
        return None
    k = ad[5:]
    if govde == "ist1_tilt":
        return "kamera"
    if govde == "ist1_pan":
        if k.startswith("miknatis"):
            return "enkoder"
        return "tilt_motor" if k.startswith(TILT_MOTOR) else "catal"
    if k.startswith(PAN_MOTOR):
        return "pan_motor"
    if k.startswith(("enk_pan_",)):
        return "enkoder"
    return None


def tepe(s):
    """0→1→0 yumuşak çan (parıltı için)."""
    s = min(max(s, 0.0), 1.0)
    return math.sin(math.pi * s) ** 2


def geri_esnek(s):
    """Yerine otururken hafif aşıp geri gelen eğri (easeOutBack)."""
    s = min(max(s, 0.0), 1.0)
    c = 1.4
    return 1 + (c + 1) * (s - 1) ** 3 + c * (s - 1) ** 2


def kamera_konumu(bak, uz, az, el):
    a, e = math.radians(az), math.radians(el)
    f = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    return np.asarray(bak) - uz * f


# ---------------------------------------------------------------- sahne
class PatlamaSahnesi(TanitimSahnesi):
    def __init__(self):
        super().__init__()
        m = self.m
        self.gruplar = {g: [] for g in GRUPLAR}
        for i in range(m.ngeom):
            g = grup_adi(m.geom(i).name, m.body(m.geom_bodyid[i]).name)
            if g:
                self.gruplar[g].append(i)
        self.gruplar = {g: np.array(v, int) for g, v in self.gruplar.items()}
        self.pan_q = m.jnt_qposadr[m.joint("ist1_pan").id]
        self.tilt_q = m.jnt_qposadr[m.joint("ist1_tilt").id]
        self.opt.sitegroup[:] = 0                  # kablo yolu noktaları: kablolar sönünce havada kalıyordu

    def bakis_acilari(self, hedef):
        """ist1 gimbalinin 'hedef' noktasına bakması için pan, tilt (rad)."""
        R = self.d.xmat[self.m.body("ist1").id].reshape(3, 3)
        pivot = self.d.xpos[self.m.body("ist1_tilt").id]
        v = R.T @ (np.asarray(hedef) - pivot)
        pan = math.atan2(v[1], v[0])
        tilt = -math.atan2(v[2], math.hypot(v[0], v[1]))
        return pan, float(np.clip(tilt, math.radians(-55), math.radians(75)))

    def kur(self, kayit, t, pan, tilt):
        p = self.kur_durum(kayit, t)            # drone + iki gimbal kayıttan
        self.d.qpos[self.pan_q], self.d.qpos[self.tilt_q] = pan, tilt
        mujoco.mj_forward(self.m, self.d)
        return p

    def patlat(self, oranlar):
        """oranlar: grup → 0..1. Geom konumları pan çerçevesinde kaydırılır."""
        Rp = self.d.xmat[self.m.body("ist1_pan").id].reshape(3, 3)
        for g, u in oranlar.items():
            if u == 0:
                continue
            self.d.geom_xpos[self.gruplar[g]] += Rp @ (np.array(GRUPLAR[g][0]) * u)

    def merkez(self, g):
        return self.d.geom_xpos[self.gruplar[g]].mean(axis=0)


# ---------------------------------------------------------------- çizim
def etiket_kart(kare, capa, kutu_xy, metinler, a, sol):
    """Sabit yerde duran kart + parçaya giden ince çizgi ve uçta halka."""
    if a <= 0.01 or capa is None:
        return kare
    kalem, baslik, alt = metinler
    im = Image.fromarray(kare); dr = ImageDraw.Draw(im, "RGBA")
    f1, f2, f3 = font(34, True), font(23), font(20, True)
    w = max(dr.textlength(baslik, font=f1), dr.textlength(alt, font=f2)) + 56
    h = 122
    x, y = kutu_xy
    x = x - w if not sol else x
    kay = (1 - yumusak(a)) * (-50 if sol else 50)
    x += kay
    al = int(235 * a)
    dr.rounded_rectangle((x, y, x + w, y + h), 14, fill=(10, 14, 22, int(215 * a)))
    dr.rounded_rectangle((x, y, x + 8, y + h), 4, fill=(*VURGU.astype(int), al))
    dr.text((x + 28, y + 14), kalem, font=f3, fill=(*VURGU.astype(int), al))
    dr.text((x + 28, y + 40), baslik, font=f1, fill=(255, 255, 255, al))
    dr.text((x + 28, y + 84), alt, font=f2, fill=(200, 208, 222, al))
    bas = np.array([x + w if sol else x, y + h / 2])
    uc = bas + (np.asarray(capa) - bas) * yumusak((a - 0.25) / 0.75)
    dr.line((*bas, *uc), fill=(255, 255, 255, al), width=3)
    if a > 0.9:
        cx, cy = capa
        dr.ellipse((cx - 9, cy - 9, cx + 9, cy + 9), outline=(*VURGU.astype(int), 255), width=3)
    return np.asarray(im)


def parilti(kare, nokta, guc):
    """Lens parlaması: yumuşak hale + dört kollu yıldız."""
    if nokta is None or guc <= 0.01:
        return kare
    k = kare.astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dx, dy = xx - nokta[0], yy - nokta[1]
    r2 = dx * dx + dy * dy
    hale = np.exp(-r2 / (2 * 38.0 ** 2)) * 1.0 + np.exp(-r2 / (2 * 140.0 ** 2)) * 0.25
    kol = (np.exp(-(dy ** 2) / (2 * 2.5 ** 2)) * np.exp(-np.abs(dx) / 260) +
           np.exp(-(dx ** 2) / (2 * 2.5 ** 2)) * np.exp(-np.abs(dy) / 180))
    isik = (hale + 0.9 * kol)[..., None] * np.array([200, 240, 255], np.float32) * guc
    return np.clip(k + isik, 0, 255).astype(np.uint8)


def nisangah(kare, nokta, tv):
    """Drone'un etrafında daralarak kilitlenen köşe çerçevesi + "KİLİT" yazısı."""
    a = yumusak((tv - 0.3) / 0.3) * (1 - yumusak((tv - 2.7) / 0.4))
    if nokta is None or a <= 0.01:
        return kare
    u = yumusak((tv - 0.3) / 0.9)
    r = 230 * (1 - u) + 46 * u
    kilit = tv > 1.2
    renk = (255, 200, 60) if kilit else (255, 255, 255)
    im = Image.fromarray(kare); dr = ImageDraw.Draw(im, "RGBA")
    x, y = nokta
    L = r * 0.45
    for sx in (-1, 1):
        for sy in (-1, 1):
            cx, cy = x + sx * r, y + sy * r
            dr.line((cx, cy, cx - sx * L, cy), fill=(*renk, int(255 * a)), width=4)
            dr.line((cx, cy, cx, cy - sy * L), fill=(*renk, int(255 * a)), width=4)
    if kilit:
        f = font(24, True)
        dr.text((x + r + 14, y - r), "KİLİT · 60 Hz", font=f, fill=(*renk, int(255 * a)))
    return np.asarray(im)


def buyuk_yazi(kare, a, satirlar, y0=None):
    if a <= 0.01:
        return kare
    im = Image.fromarray(kare); dr = ImageDraw.Draw(im, "RGBA")
    y = y0 if y0 is not None else H / 2 - sum(b + 18 for _, b, _, _ in satirlar) / 2
    for metin, boy, kalin, renk in satirlar:
        f = font(boy, kalin); w = dr.textlength(metin, font=f)
        dr.text(((W - w) / 2, y + (1 - a) * 24), metin, font=f, fill=(*renk, int(255 * a)))
        y += boy + 18
    return np.asarray(im)


def karart(kare, a, renk=(11, 37, 69)):
    if a <= 0:
        return kare
    return (kare * (1 - a) + np.array(renk) * a).astype(np.uint8)


def sinema_bantlari(kare, a):
    """Üstte ve altta ince siyah bant: sinematik oran hissi."""
    if a <= 0:
        return kare
    b = int(70 * a)
    kare = kare.copy()
    kare[:b] = (kare[:b] * 0.0).astype(np.uint8)
    kare[H - b:] = (kare[H - b:] * 0.0).astype(np.uint8)
    return kare


def filigran(kare):
    im = Image.fromarray(kare); dr = ImageDraw.Draw(im, "RGBA")
    s = "BEY-STAR · MuJoCo fizik simülasyonu"
    dr.text((W - 30 - dr.textlength(s, font=font(22)), H - 100), s, font=font(22), fill=(255, 255, 255, 170))
    return np.asarray(im)


# ---------------------------------------------------------------- kamera yolu
# (zaman, bakılan nokta, uzaklık, azimut, yükseklik açısı); aralar yumuşak geçiş
YOL = [
    (0.0, GIMBAL + [0.9, 0.0, -0.05], 1.55, 18, -4),     # omuz üstü: gimbal önde, drone ileride
    (3.0, GIMBAL + [0.0, 0.0, -0.40], 1.85, 112, -4),   # istasyonun önü, bütün sehpa kadrajda
    (5.0, GIMBAL + [0.0, 0.0, 0.08], 0.64, 152, -12),    # öne dolanıp dalış
    (8.4, GIMBAL + [0.0, 0.0, 0.11], 0.70, 200, -12),    # ayrılma boyunca yavaş dönüş
    (10.4, GIMBAL + [0.0, 0.0, 0.10], 0.68, 245, -10),
    (11.4, GIMBAL + [0.0, 0.0, 0.0], 0.70, 262, -8),
    (13.4, GIMBAL + [0.0, 0.0, 0.0], 0.58, 272, -6),
]


def kamera(tv):
    for a, b in zip(YOL[:-1], YOL[1:]):
        if tv <= b[0]:
            s = yumusak((tv - a[0]) / (b[0] - a[0]))
            return (a[1] + s * (b[1] - a[1]), a[2] * (b[2] / a[2]) ** s,
                    a[3] + s * (b[3] - a[3]), a[4] + s * (b[4] - a[4]))
    b = YOL[-1]
    return b[1], b[2], b[3], b[4]


# ---------------------------------------------------------------- kare
class Video:
    def __init__(self):
        self.k = Kayit("uzak")
        self.s = PatlamaSahnesi()
        self.etiket_yeri = {}

    def acilar(self, tv, p):
        """Gimbal: önce drone'u izler, sonunda izleyiciye döner."""
        s = self.s
        pd, td = s.bakis_acilari(p)
        if tv < TOPLA_1:
            return pd, td
        bak, uz, az, el = kamera(min(tv + 0.4, SON))
        pv, tvz = s.bakis_acilari(kamera_konumu(bak, uz, az, el))
        u = yumusak((tv - TOPLA_1) / 1.3)
        dp = (pv - pd + math.pi) % (2 * math.pi) - math.pi
        return pd + u * dp, td + u * (tvz - td)

    def oranlar(self, tv):
        o = {}
        for g, (_, t0, _) in GRUPLAR.items():
            if tv < TOPLA_0:
                o[g] = yumusak((tv - t0) / PATLA_S)
            else:
                o[g] = 1 - geri_esnek((tv - TOPLA_0) / (TOPLA_1 - TOPLA_0))
        return o

    def kare(self, tv):
        s, k = self.s, self.k
        t = DRONE_T + 0.6 * tv                       # drone ağır çekimde süzülür
        p0, _ = k.drone(t)
        pan, tilt = self.acilar(tv, p0)
        s.animasyon(tv, [pan, tilt, *k.gimbal(t)[2:]])
        p = s.kur(k, t, pan, tilt)

        # kablolar ayrılmadan önce söner, birleşince geri gelir
        kablo_a = 1 - yumusak((tv - 4.6) / 0.4) + yumusak((tv - TOPLA_1) / 0.6)
        kablo_a = min(max(kablo_a, 0), 1)
        s.m.tendon_rgba[:] = s.tendon_rgba * [1, 1, 1, kablo_a]
        s.m.tendon_width[:] = s.tendon_w * max(kablo_a, 1e-4)

        oran = self.oranlar(tv)
        s.patlat(oran)
        bak, uz, az, el = kamera(tv)
        isin_a = yumusak((tv - 0.5) / 0.5) * (1 - yumusak((tv - 2.6) / 0.5))
        isin_a *= tv < BASLA                       # açılış çıkarıldı: ışın ve nişangâh hiç görünmez
        isinlar = [(s.kamera_konumu("ist1"), p)] if isin_a > 0.05 else []
        kare = s.ciz(bak, uz, az, el, isinlar)

        # parıltı: her parça ayrılırken bir kez parlar
        vurgulu = [g for g, (_, t0, _) in GRUPLAR.items() if t0 - 0.1 < tv < t0 + PATLA_S + 0.5]
        guc = max([tepe((tv - GRUPLAR[g][1] + 0.1) / (PATLA_S + 0.6)) for g in vurgulu], default=0)
        maske = None
        if vurgulu and guc > 0.02:
            maske = s.maske(kare, bak, uz, az, el, list(np.concatenate([s.gruplar[g] for g in vurgulu])))

        odak = 0.35 + 0.65 * yumusak((tv - 2.2) / 1.6)           # dalışla birlikte arka plan bulanır
        derinlik = s.derinlik(bak, uz, az, el)
        kare = alan_derinligi(kare, derinlik, uz, odak)
        kare = parlat(kare, maske, guc)

        # etiketler: ayrılmadan sonra gelir, birleşmede gider
        for g, (_, t0, metin) in GRUPLAR.items():
            a = yumusak((tv - t0 - 0.35) / 0.5) * (1 - yumusak((tv - TOPLA_0 + 0.3) / 0.4))
            if a <= 0.01:
                continue
            c = izdusum(s.buyuk, [s.merkez(g)], W, H)
            capa = None if c is None else c[0]
            if g not in self.etiket_yeri and capa is not None:
                self.etiket_yeri[g] = capa[0] < W * 0.52
            sol = self.etiket_yeri.get(g, True)
            yanlar = sorted([h for h in GRUPLAR if self.etiket_yeri.get(h, True) == sol],
                            key=lambda h: GRUPLAR[h][1])
            sira = yanlar.index(g) if g in yanlar else 0
            kutu = (70 if sol else W - 70, 150 + sira * 150)
            kare = etiket_kart(kare, capa, kutu, metin, a, sol)

        # açılış: drone'un üstüne kapanan nişangâh
        if tv < BASLA:
            c = izdusum(s.buyuk, [p], W, H)
            kare = nisangah(kare, None if c is None else c[0], tv)
        # açılış yazısı
        if tv < 3.0:
            a = yumusak((tv - 0.4) / 0.6) * (1 - yumusak((tv - 2.3) / 0.5))
            kare = buyuk_yazi(kare, a, [("İSTASYON 1", 30, True, tuple(VURGU.astype(int))),
                                        ("Drone'u kilitledi.", 72, True, (255, 255, 255))], y0=H - 300)
        # ayrık dururken alt yazı
        if 8.4 <= tv < TOPLA_0:
            a = yumusak((tv - 8.4) / 0.5) * (1 - yumusak((tv - TOPLA_0 + 0.4) / 0.4))
            kare = buyuk_yazi(kare, a, [("5 parça · 2 eksen · 0,09° adım", 46, True, (255, 255, 255))], y0=H - 150)

        # final: lens parıltısı ve kapanış
        if tv > TOPLA_1 + 0.8:
            lens = s.d.geom_xpos[s.m.geom("ist1_lens_cam").id]
            c = izdusum(s.buyuk, [lens], W, H)
            g = tepe((tv - TOPLA_1 - 0.8) / 1.4) * 1.4
            kare = parilti(kare, None if c is None else c[0], g)
        if tv > SON - 1.1:
            a = yumusak((tv - (SON - 1.1)) / 0.7)
            kare = karart(kare, 0.82 * a)
            kare = buyuk_yazi(kare, a, [("Her istasyon bir göz.", 84, True, (255, 255, 255))])

        kare = sinema_bantlari(kare, 1.0)
        if tv < SON - 1.1:
            kare = filigran(kare)
        return kare


def main(deneme=False):
    v = Video()
    if deneme:
        for tv in (3.0, 4.0, 5.4, 9.4, 13.2):
            Image.fromarray(v.kare(tv)).save(KAYIT / f"patlama_deneme_{tv:04.1f}.png")
            print("deneme", tv, flush=True)
        return
    yaz = imageio.get_writer(KAYIT / "patlama.mp4", fps=FPS, codec="libx264", quality=9, macro_block_size=8)
    n = int((SON - BASLA) * FPS)
    for i in range(n):
        yaz.append_data(v.kare(BASLA + i / FPS))
        if i % 60 == 0:
            print(f"{i / FPS:5.1f} / {SON:.1f} s", flush=True)
    yaz.close()
    print("kaydedildi:", KAYIT / "patlama.mp4")


if __name__ == "__main__":
    main(deneme="--deneme" in sys.argv)
