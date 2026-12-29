"""Sunum için: iki istasyon birlikte nasıl çalışır? (~16 s, 1920×1080)

  0,0– 3,0  1. istasyon alanı tarar, drone'u bulur (nişangâh)
  3,0– 4,6  1. istasyonun bakış ışını: yön belli, uzaklık bilinmiyor ("?" noktaları)        ← durak A
  4,6– 9,2  2. istasyon yalnız bu ışın boyunca arar; köşede 2. kameranın gözü, epipolar çizgi ← durak B
  9,2–12,4  2. istasyon kilitlenir; iki ışın kesişir → 3B konum ve simülasyonun gerçek hatası ← durak C
 12,4–16,0  drone hareket eder, iki gimbal birlikte izler, sayılar canlı akar

Gimbal açıları çizim için hesaplanır (bakış yönü); ekrandaki konum ve hata sayısı simülasyonun gerçek
üçgenleme kaydından (ucgenleme_uzak) gelir.

Çalıştırma (sim3b içinde):
  python video_ucgen.py --deneme   → kayitlar/ucgen_deneme_*.png
  python video_ucgen.py            → kayitlar/ucgen.mp4
"""
import math
import sys

import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from video_calisma import bak_kamerasi, izdusum
from video_sunum import FPS, H, KAYIT, W, X1, X2, Y1, Y2, ZG, Kayit, font
from video_tanitim import VURGU, TanitimSahnesi, yumusak

SON = 16.0
T0 = 20.0                                   # 'uzak' uçuşunda başlangıç anı (drone ~5 m önde)
SARI = np.array([1.0, 0.80, 0.15, 0.95])
CAM = np.array([0.24, 0.78, 1.0, 0.95])
ORTA = np.array([(X1 + X2) / 2, (Y1 + Y2) / 2, ZG])
GOZ_W, GOZ_H = 640, 400
FOVY = 17.062

# zaman çizelgesi
BULMA = 3.0             # 1. istasyon drone'a kilitlenir
ISIN_UZA = (3.0, 3.8)   # ışın uzar
SORU = (3.5, 4.2)       # "?" noktaları belirir
DONUS2 = (4.6, 5.4)     # 2. istasyon ışının başına döner
ARAMA = (5.4, 8.8)      # 2. istasyon ışın boyunca tarar
KILIT2 = 8.8
KESISIM = (9.2, 9.8)
HAREKET = 12.4          # drone tekrar gerçek hızda


def tsim(tv):
    """Video zamanı → simülasyon zamanı: önce ağır çekim, sonra gerçek hız."""
    if tv <= HAREKET:
        return T0 + 0.06 * tv
    u = min((tv - HAREKET) / 1.0, 1.0)
    return T0 + 0.06 * HAREKET + (tv - HAREKET) * (0.06 + 0.94 * u * 0.5) if u < 1 else \
        T0 + 0.06 * HAREKET + 0.53 + (tv - HAREKET - 1.0)


class UcgenSahnesi(TanitimSahnesi):
    def __init__(self):
        super().__init__()
        m = self.m
        self.q = {(a, e): m.jnt_qposadr[m.joint(f"{a}_{e}").id] for a in ("ist1", "ist2") for e in ("pan", "tilt")}
        self.opt.sitegroup[:] = 0                  # Sahne.goz (400×640) zaten var; yenisi siyah çiziyordu
        m.vis.global_.fovy = 72                   # geniş açı: iki istasyon ve drone aynı kadrajda

    def bakis(self, ist, hedef):
        R = self.d.xmat[self.m.body(ist).id].reshape(3, 3)
        pivot = self.d.xpos[self.m.body(f"{ist}_tilt").id]
        v = R.T @ (np.asarray(hedef) - pivot)
        return math.atan2(v[1], v[0]), -math.atan2(v[2], math.hypot(v[0], v[1]))

    def kur(self, kayit, t, acilar):
        p = self.kur_durum(kayit, t)
        for (a, e), adr in self.q.items():
            self.d.qpos[adr] = acilar[a][0 if e == "pan" else 1]
        mujoco.mj_forward(self.m, self.d)
        return p

    def kam(self, ist):
        i = self.m.camera(f"{ist}_kamera").id
        return self.d.cam_xpos[i].copy(), self.d.cam_xmat[i].reshape(3, 3).copy()

    def ciz(self, pos, hedef, cizgiler=(), kureler=()):
        bak, uz, az, el = bak_kamerasi(pos, hedef)
        kam = mujoco.MjvCamera(); kam.lookat[:] = bak; kam.distance, kam.azimuth, kam.elevation = uz, az, el
        r = self.buyuk
        r.update_scene(self.d, kam, scene_option=self.opt)
        sc = r.scene
        for a, b, rgba, yar in cizgiler:
            if sc.ngeom >= sc.maxgeom:
                break
            g = sc.geoms[sc.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9),
                                np.asarray(rgba, np.float32))
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, yar, np.asarray(a, float), np.asarray(b, float))
            sc.ngeom += 1
        for p, yar, rgba in kureler:
            if sc.ngeom >= sc.maxgeom:
                break
            g = sc.geoms[sc.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([yar, 0, 0]), np.asarray(p, float),
                                np.eye(3).ravel(), np.asarray(rgba, np.float32))
            sc.ngeom += 1
        return r.render()

    def goz_goruntusu(self, ist):
        self.goz.update_scene(self.d, f"{ist}_kamera", scene_option=self.opt)
        g = (self.goz.render().astype(float) @ [0.299, 0.587, 0.114]).astype(np.uint8)
        return np.stack([g] * 3, -1)

    def goze_izdusum(self, ist, noktalar):
        """Noktaların ist kamerasındaki piksel konumları (kameranın arkasındakiler None)."""
        pos, R = self.kam(ist)
        f = (GOZ_H / 2) / math.tan(math.radians(FOVY) / 2)
        out = []
        for P in noktalar:
            c = R.T @ (np.asarray(P) - pos)
            out.append(None if c[2] > -0.05 else (GOZ_W / 2 + f * c[0] / -c[2], GOZ_H / 2 - f * c[1] / -c[2]))
        return out


# ---------------------------------------------------------------- 2B çizimler
def kesikli(dr, pts, renk, gen=4, parca=18, bosluk=12):
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        L = math.hypot(x1 - x0, y1 - y0)
        if L < 1:
            continue
        n = int(L // (parca + bosluk)) + 1
        for i in range(n):
            a = i * (parca + bosluk) / L; b = min((i * (parca + bosluk) + parca) / L, 1)
            dr.line((x0 + (x1 - x0) * a, y0 + (y1 - y0) * a, x0 + (x1 - x0) * b, y0 + (y1 - y0) * b),
                    fill=renk, width=gen)


def nisangah(dr, x, y, r, renk, a, yazi=None):
    L = r * 0.45
    for sx in (-1, 1):
        for sy in (-1, 1):
            cx, cy = x + sx * r, y + sy * r
            dr.line((cx, cy, cx - sx * L, cy), fill=(*renk, int(255 * a)), width=4)
            dr.line((cx, cy, cx, cy - sy * L), fill=(*renk, int(255 * a)), width=4)
    if yazi:
        dr.text((x + r + 12, y - r - 4), yazi, font=font(22, True), fill=(*renk, int(255 * a)))


def altyazi(kare, a, no, metin, alt=None):
    """Sol altta numaralı adım kartı."""
    if a <= 0.01:
        return kare
    im = Image.fromarray(kare); dr = ImageDraw.Draw(im, "RGBA")
    f1, f2 = font(40, True), font(26)
    w = max(dr.textlength(metin, font=f1), dr.textlength(alt or "", font=f2)) + 150
    h = 128 if alt else 96
    x, y = (W - w) / 2, H - 100 - h + (1 - a) * 30            # ortada: iki istasyon alt köşelerde kalsın
    dr.rounded_rectangle((x, y, x + w, y + h), 16, fill=(10, 14, 22, int(215 * a)))
    dr.ellipse((x + 24, y + 22, x + 76, y + 74), fill=(*VURGU.astype(int), int(255 * a)))
    dr.text((x + 50, y + 48), str(no), font=font(32, True), anchor="mm", fill=(10, 14, 22, int(255 * a)))
    dr.text((x + 98, y + 22), metin, font=f1, fill=(255, 255, 255, int(255 * a)))
    if alt:
        dr.text((x + 98, y + 76), alt, font=f2, fill=(200, 208, 222, int(255 * a)))
    return np.asarray(im)


def okuma(kare, a, satirlar):
    """Sağ üstte canlı sayı kartı."""
    if a <= 0.01:
        return kare
    im = Image.fromarray(kare); dr = ImageDraw.Draw(im, "RGBA")
    x, y, w = W - 60 - 470, 110, 470
    h = 40 + 62 * len(satirlar)
    dr.rounded_rectangle((x, y, x + w, y + h), 16, fill=(10, 14, 22, int(215 * a)))
    dr.text((x + 28, y + 18), "ÜÇGENLEME · CANLI", font=font(22, True), fill=(*VURGU.astype(int), int(255 * a)))
    for i, (ad, deger) in enumerate(satirlar):
        yy = y + 54 + i * 62
        dr.text((x + 28, yy + 6), ad, font=font(26), fill=(200, 208, 222, int(255 * a)))
        dr.text((x + w - 28, yy), deger, font=font(38, True), anchor="ra", fill=(255, 255, 255, int(255 * a)))
    return np.asarray(im)


def sinema(kare):
    kare = kare.copy(); kare[:70] = 0; kare[H - 70:] = 0
    return kare


def filigran(kare):
    im = Image.fromarray(kare); dr = ImageDraw.Draw(im, "RGBA")
    s = "BEY-STAR · MuJoCo fizik simülasyonu"
    dr.text((W - 30 - dr.textlength(s, font=font(22)), H - 100), s, font=font(22), fill=(255, 255, 255, 170))
    return np.asarray(im)


# ---------------------------------------------------------------- video
class Video:
    def __init__(self):
        self.k = Kayit("uzak")
        self.s = UcgenSahnesi()
        p, _ = self.k.drone(T0)
        self.s.kur(self.k, T0, {"ist1": (0, 0), "ist2": (0, 0)})
        self.c1, _ = self.s.kam("ist1")
        self.u = (p - self.c1) / np.linalg.norm(p - self.c1)     # 1. istasyonun ışın yönü (bulduğu an)
        self.s_drone = float(np.linalg.norm(p - self.c1))
        print(f"drone 1. istasyondan {self.s_drone:.2f} m, bazın ortasından {np.linalg.norm(p - ORTA):.2f} m")
        # drone 2. kameranın görüş alanına ne zaman giriyor (durak B için)
        for tv in np.arange(ARAMA[0], ARAMA[1], 0.05):
            c2 = self.s.kam("ist2")[0]
            a = self.isin_noktasi(self.arama_s(tv)) - c2; b = p - c2
            aci = math.degrees(math.acos(a @ b / np.linalg.norm(a) / np.linalg.norm(b)))
            if aci < 7.0:
                print(f"drone 2. kameranın kadrajında (sapma < 7°): {tv:.2f} s"); break

    def kamera(self, tv):
        """Arkadan ve yukarıdan: iki istasyon alt köşelerde, ışınlar drone'da birleşir; yavaş itme."""
        u = yumusak(tv / SON)
        pos = np.array([-9.8, 0.0, 4.75]) * (1 - u) + np.array([-9.6, 0.0, 4.5]) * u
        hedef = np.array([-5.4, 0.0, 0.8]) * (1 - u) + np.array([-5.2, 0.0, 0.9]) * u
        return pos, hedef

    def isin_noktasi(self, s):
        return self.c1 + self.u * s

    def arama_s(self, tv):
        """2. istasyonun baktığı noktanın 1. ışın üzerindeki uzaklığı."""
        s0 = 1.2
        if tv < ARAMA[0]:
            return s0
        if tv < ARAMA[1]:
            return s0 + (self.s_drone - s0) * yumusak((tv - ARAMA[0]) / (ARAMA[1] - ARAMA[0]))
        return self.s_drone

    def acilar(self, tv, p):
        s = self.s
        # 1. istasyon: tarar, sonra drone'u izler
        hedef1 = s.bakis("ist1", p)
        if tv < BULMA:
            tarama = math.radians(-38) * (1 - yumusak(tv / BULMA))
            a1 = (hedef1[0] + tarama, hedef1[1] + math.radians(4) * math.sin(tv * 2.2) * (1 - tv / BULMA))
        else:
            a1 = hedef1
        # 2. istasyon: önce ileri bakar, sonra ışın boyunca arar, sonra drone'u izler
        bos = (0.0, 0.0)
        if tv < DONUS2[0]:
            a2 = bos
        elif tv < HAREKET:
            hedef2 = s.bakis("ist2", self.isin_noktasi(self.arama_s(tv)) if tv < KILIT2 else p)
            w = yumusak((tv - DONUS2[0]) / (DONUS2[1] - DONUS2[0]))
            a2 = (bos[0] + w * (hedef2[0] - bos[0]), bos[1] + w * (hedef2[1] - bos[1]))
        else:
            a2 = s.bakis("ist2", p)
        return {"ist1": a1, "ist2": a2}

    def kare(self, tv):
        s, k = self.s, self.k
        t = tsim(tv)
        p0, _ = k.drone(t)
        # açılar bir önceki konuma göre (gimbal pivotları açıdan bağımsız)
        s.kur(k, t, {"ist1": (0, 0), "ist2": (0, 0)})
        ac = self.acilar(tv, p0)
        s.animasyon(tv, [*ac["ist1"], *ac["ist2"]])
        p = s.kur(k, t, ac)
        c1, _ = s.kam("ist1"); c2, _ = s.kam("ist2")
        u1 = (p - c1) / np.linalg.norm(p - c1)

        cizgiler, kureler = [], []
        # 1. ışın: bulunca uzar; hareket kısmında drone'u izler
        if tv >= ISIN_UZA[0]:
            uz = 14.0 * yumusak((tv - ISIN_UZA[0]) / (ISIN_UZA[1] - ISIN_UZA[0]))
            yon = self.u if tv < HAREKET else u1
            cizgiler.append((c1, c1 + yon * max(uz, 0.05), SARI, 0.010))
        # "?" adayları
        soru_a = yumusak((tv - SORU[0]) / 0.5) * (1 - yumusak((tv - KESISIM[0]) / 0.5))
        adaylar = [self.isin_noktasi(sv) for sv in np.arange(2.0, 13.5, 1.5)]
        if soru_a > 0.02:
            for q in adaylar:
                kureler.append((q, 0.05, np.array([1.0, 1.0, 1.0, 0.85 * soru_a])))
        # 2. istasyonun bakışı
        if tv >= DONUS2[0]:
            hedef2 = self.isin_noktasi(self.arama_s(tv)) if tv < KILIT2 else p
            uzunluk = np.linalg.norm(hedef2 - c2) + (0.0 if tv >= KILIT2 else 0.6)
            yon2 = (hedef2 - c2) / np.linalg.norm(hedef2 - c2)
            if tv >= HAREKET:
                yon2 = (p - c2) / np.linalg.norm(p - c2); uzunluk = np.linalg.norm(p - c2)
            a = yumusak((tv - DONUS2[0]) / 0.5)
            cizgiler.append((c2, c2 + yon2 * (uzunluk if tv >= KILIT2 else uzunluk * a + 0.05), CAM, 0.010))
            if KILIT2 <= tv:
                cizgiler[-1] = (c2, c2 + yon2 * (np.linalg.norm(p - c2) + 1.2), CAM, 0.010)
        # kesişim parıltısı
        kes_a = yumusak((tv - KESISIM[0]) / (KESISIM[1] - KESISIM[0]))
        if kes_a > 0.01:
            nab = 0.5 + 0.5 * math.sin(tv * 6)
            kureler.append((p, 0.16 + 0.05 * nab, np.array([1.0, 1.0, 1.0, 0.22 * kes_a])))
            kureler.append((p, 0.07, np.array([1.0, 0.95, 0.5, 0.75 * kes_a])))

        pos, hedef = self.kamera(tv)
        kare = s.ciz(pos, hedef, cizgiler, kureler)

        im = Image.fromarray(kare); dr = ImageDraw.Draw(im, "RGBA")
        # 1. istasyon nişangâhı
        c = izdusum(s.buyuk, [p], W, H)
        if c is not None:
            x, y = c[0]
            a = yumusak((tv - 1.8) / 0.4) * (1 - yumusak((tv - 4.4) / 0.4))
            if a > 0.01:
                r = 160 * (1 - yumusak((tv - 1.8) / 1.2)) + 34
                kil = tv >= BULMA
                nisangah(dr, x, y, r, (255, 200, 60) if kil else (255, 255, 255), a, "1. İSTASYON · KİLİT" if kil else None)
        # "?" etiketleri
        if soru_a > 0.05:
            pts = izdusum(s.buyuk, adaylar, W, H)
            if pts is not None:
                for (x, y) in pts:
                    if 0 < x < W and 70 < y < H - 70:
                        dr.text((x + 10, y - 34), "?", font=font(34, True), fill=(255, 255, 255, int(235 * soru_a)))
        kare = np.asarray(im).copy()

        # köşede 2. kameranın gözü + epipolar çizgi
        goz_a = yumusak((tv - 5.0) / 0.5) * (1 - yumusak((tv - 10.4) / 0.5))
        if goz_a > 0.01:
            g = Image.fromarray(s.goz_goruntusu("ist2")); gd = ImageDraw.Draw(g, "RGBA")
            ep = [q for q in s.goze_izdusum("ist2", [self.isin_noktasi(v) for v in np.linspace(0.6, 30, 80)])
                  if q is not None]
            if len(ep) > 1:
                kesikli(gd, ep, (255, 200, 60, 255), gen=3, parca=14, bosluk=9)
            dq = s.goze_izdusum("ist2", [p])[0]
            if dq is not None and tv >= KILIT2:
                nisangah(gd, dq[0], dq[1], 26, (60, 200, 255), 1.0)
            ust = g.resize((720, 450), Image.LANCZOS)
            cer = Image.new("RGB", (736, 520), (10, 14, 22)); cer.paste(ust, (8, 62))
            cd = ImageDraw.Draw(cer)
            cd.text((20, 14), "2. istasyonun gözü", font=font(26, True), fill=(255, 255, 255))
            cd.text((285, 18), "kesikli: epipolar çizgi", font=font(22), fill=(255, 200, 60))
            yx, yy = W - 60 - 736, 100
            bolge = kare[yy:yy + 520, yx:yx + 736].astype(np.float32)
            kare[yy:yy + 520, yx:yx + 736] = (bolge * (1 - goz_a) + np.asarray(cer) * goz_a).astype(np.uint8)

        # canlı sayılar (simülasyonun gerçek üçgenlemesi)
        oku_a = yumusak((tv - 9.8) / 0.5)
        o = k.olcum(t)
        if o is not None and oku_a > 0.01:
            kes = o[1]
            satir = [("bazın ortasına uzaklık", f"{np.linalg.norm(kes - ORTA):.2f} m".replace(".", ",")),
                     ("yerden yükseklik", f"{kes[2]:.2f} m".replace(".", ",")),
                     ("gerçeğe göre hata", f"{1000 * np.linalg.norm(o[1] - o[0]):.0f} mm")]
            kare = okuma(kare, oku_a, satir)

        # adım kartları
        adimlar = [(0.3, 2.9, 1, "1. istasyon alanı tarar", None),
                   (3.1, 4.9, 1, "Drone'u buldu: yönü belli, uzaklığı değil",
                    "drone sarı ışının üstünde herhangi bir yerde olabilir"),
                   (5.0, 9.1, 2, "2. istasyon yalnız bu ışın boyunca arar",
                    "ışının 2. kameradaki görüntüsü: epipolar çizgi"),
                   (9.3, 12.3, 3, "İki ışının kesiştiği yer: 3B konum",
                    "iki kamera aynı tetikle, aynı anda çeker"),
                   (12.6, SON + 1, 3, "Drone kaçar, iki göz birlikte izler", "saniyede 60 ölçüm")]
        for t0, t1, no, m, alt in adimlar:
            a = yumusak((tv - t0) / 0.35) * (1 - yumusak((tv - t1) / 0.3))
            kare = altyazi(kare, a, no, m, alt)

        return filigran(sinema(kare))


def main(deneme=False):
    v = Video()
    if deneme:
        for tv in (1.5, 3.4, 4.5, 6.2, 7.4, 9.0, 11.2, 14.5):
            Image.fromarray(v.kare(tv)).save(KAYIT / f"ucgen_deneme_{tv:04.1f}.png")
            print("deneme", tv, flush=True)
        return
    yaz = imageio.get_writer(KAYIT / "ucgen.mp4", fps=FPS, codec="libx264", quality=9, macro_block_size=8)
    for i in range(int(SON * FPS)):
        yaz.append_data(v.kare(i / FPS))
        if i % 60 == 0:
            print(f"{i / FPS:5.1f} / {SON:.1f} s", flush=True)
    yaz.close()
    print("kaydedildi:", KAYIT / "ucgen.mp4")


if __name__ == "__main__":
    main(deneme="--deneme" in sys.argv)
