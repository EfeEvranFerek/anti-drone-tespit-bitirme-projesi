"""Çalışma kaydı videosu: sistem çalışırken elde tutulan bir kamerayla çekilmiş gibi kesintisiz tek çekim.

Akış (senaryo 'uzak': drone 4 m'den 8 m'ye gidip gelir):
  gimbal yakın çekim (arama → kilitlenme) → geniş görünüm → 2. istasyonun omzunun üstünden drone'a bakış
  → masaya yürüme → dizüstü ekranına yaklaşma → ekran kaydı (izleme yazılımı, tam ekran) → geri çıkış.
Dizüstü ekranındaki arayüz her karede yeniden çizilir ve 3B sahnede ekrana perspektifle yerleştirilir.
Arayüz: iki kamera görüntüsü, üstten harita (bakış ışınları, iz, 4/6/8 m halkaları), ölçülen konum ve
mesafe, gimbal durumu, hata–zaman ve hata–mesafe grafikleri, istatistikler. Gerçek konum simülasyonda
bilindiği için hata da gösterilir ("doğrulama").

Veriler kayıtlardan yeniden oynatılır (video_sunum.Kayit). Yeni fizik hesabı yok.

Çalıştırma:  python video_calisma.py [senaryo] [--deneme]  → kayitlar/calisma_<senaryo>.mp4 (1920×1080, 30 fps)
"""
import math
import re
import sys
from pathlib import Path

import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from gimbal_takip import CX, CY, F_PX
from parcalar import KAMERA
from sinif import ISTASYONLAR
from video_sunum import KAYIT, FPS, H, W, X1, X2, Y1, Y2, ZG, Kayit, Sahne, font

UW, UH = 1728, 1080                  # arayüz (16:10)
ORTA = np.array([(X1 + X2) / 2, (Y1 + Y2) / 2, ZG])
RENK = dict(zemin=(16, 19, 26), panel=(26, 30, 40), cizgi=(55, 62, 78), yazi=(220, 225, 235),
            soluk=(140, 148, 165), yesil=(80, 220, 110), turuncu=(255, 175, 50), mavi=(110, 170, 255),
            sari=(255, 215, 60), kirmizi=(235, 70, 70))


def beklenen_egri():
    """kalibrasyon_ozet.txt'ten Monte Carlo (yalnız AS5600, kalibrasyon kusursuz) 4/6/8 m değerleri."""
    try:
        s = (KAYIT / "kalibrasyon_ozet.txt").read_text(encoding="utf-8")
        d = {int(z): float(v) for z, v in re.findall(r"MC (\d) m \(AS5600 \+ kalibrasyon\): RMS [\d.]+ mm "
                                                     r"\(kalibrasyonsuz ([\d.]+)\)", s)}
        return [(z, d[z]) for z in sorted(d)]
    except (OSError, KeyError):
        return []


# ---------------------------------------------------------------- arayüz
class Arayuz:
    def __init__(self, kayit):
        self.k = kayit
        self.iz_g, self.iz_o = [], []          # (t, nokta) gerçek / ölçülen
        self.hatalar = []                      # (t, Z, hata mm)
        self.beklenen = beklenen_egri()
        self.son_t = -1.0

    def _guncelle(self, t):
        if t <= self.son_t:
            return
        m = (self.k.ut > self.son_t) & (self.k.ut <= t)
        for ti, g, o in zip(self.k.ut[m], self.k.ug[m], self.k.uk[m]):
            self.iz_g.append((ti, g)); self.iz_o.append((ti, o))
            self.hatalar.append((ti, float(np.linalg.norm(g - ORTA)), 1000 * float(np.linalg.norm(o - g))))
        self.son_t = t

    def ciz(self, t, gozler):
        self._guncelle(t)
        im = Image.new("RGB", (UW, UH), RENK["zemin"]); dr = ImageDraw.Draw(im)
        self._baslik(dr, t)
        for n, ad in enumerate(ISTASYONLAR):
            self._kamera(im, dr, 16, 64 + n * 372, ad, n, t, gozler[n])
        self._gimbal(dr, 16, 808, t)
        self._harita(im, 592, 64, 560, 560, t)
        self._konum(dr, 592, 640, 560, 424, t)
        self._hata_zaman(dr, 1168, 64, 544, 300, t)
        self._hata_mesafe(dr, 1168, 380, 544, 340)
        self._istatistik(dr, 1168, 736, 544, 328, t)
        return im

    # --- parçalar
    def _kutu(self, dr, x, y, w, h, baslik):
        dr.rounded_rectangle((x, y, x + w, y + h), 8, fill=RENK["panel"], outline=RENK["cizgi"])
        dr.text((x + 14, y + 8), baslik, font=font(19, True), fill=RENK["soluk"])

    def _baslik(self, dr, t):
        dr.rectangle((0, 0, UW, 48), fill=(10, 12, 18))
        dr.text((16, 10), "BEY-STAR  ·  İzleme ve Konumlandırma", font=font(24, True), fill=RENK["yazi"])
        x = 640
        etiketler = [(f"tetik {KAMERA['tetik_hz']} Hz", RENK["mavi"]), ("NUCLEO ×2 bağlı", RENK["yesil"])]
        for n, ad in enumerate(ISTASYONLAR):
            s = self.k.kare(t, n)
            takip = s is not None and s[13] == 1
            etiketler.append((f"{ad} {'TAKİP' if takip else 'ARAMA'}", RENK["yesil"] if takip else RENK["turuncu"]))
        for metin, renk in etiketler:
            w = dr.textlength(metin, font=font(18, True)) + 26
            dr.rounded_rectangle((x, 11, x + w, 37), 13, outline=renk, width=2)
            dr.text((x + 13, 14), metin, font=font(18, True), fill=renk)
            x += w + 12
        dr.text((UW - 150, 12), f"t = {t:6.2f} s", font=font(22, True), fill=RENK["yazi"])

    def _kamera(self, im, dr, x, y, ad, n, t, goz):
        self._kutu(dr, x, y, 560, 360, f"{ad} kamerası · OV9281 mono · 8 mm")
        g = cv2.resize(goz, (540, 315), interpolation=cv2.INTER_AREA)
        im.paste(Image.fromarray(g), (x + 10, y + 36))
        sx, sy = 540 / 1280, 315 / 800
        ox, oy = x + 10, y + 36
        dr.line((ox + CX * sx - 12, oy + CY * sy, ox + CX * sx + 12, oy + CY * sy), fill=RENK["yesil"], width=2)
        dr.line((ox + CX * sx, oy + CY * sy - 12, ox + CX * sx, oy + CY * sy + 12), fill=RENK["yesil"], width=2)
        s = self.k.kare(t, n)
        if s is not None and not np.isnan(s[2]):
            u, v = ox + s[2] * sx, oy + s[3] * sy
            dr.ellipse((u - 13, v - 13, u + 13, v + 13), outline=RENK["kirmizi"], width=3)
            dr.text((ox + 8, oy + 290), f"Δu {s[2] - CX:+6.1f} px   Δv {s[3] - CY:+6.1f} px",
                    font=font(17), fill=RENK["yazi"])

    def _gimbal(self, dr, x, y, t):
        self._kutu(dr, x, y, 560, 256, "Gimbal (AS5600 enkoder, tetik anında)")
        f = font(19)
        dr.text((x + 14, y + 42), "            pan        tilt       mesafe", font=f, fill=RENK["soluk"])
        p, _ = self.k.drone(t)
        for n, ad in enumerate(ISTASYONLAR):
            s = self.k.kare(t, n)
            if s is None:
                continue
            uz = math.dist((*ISTASYONLAR[ad], ZG), p)
            dr.text((x + 14, y + 76 + n * 34), f"{ad}   {math.degrees(s[4]):+7.2f}°   {math.degrees(-s[5]):+7.2f}°   "
                                              f"{uz:5.2f} m", font=f, fill=RENK["yazi"])
        dr.text((x + 14, y + 156), "çözünürlük 0,088° · 1 piksel = 0,0215°", font=font(17), fill=RENK["soluk"])
        dr.text((x + 14, y + 184), f"kayış 1:3 · motor 1/16 adım · görüntü gecikmesi ~{KAMERA['gecikme_ms'][0]:.0f} ms",
                font=font(17), fill=RENK["soluk"])
        dr.text((x + 14, y + 212), "baz 5,00 m · üçgenleme: iki ışının en yakın noktası", font=font(17),
                fill=RENK["soluk"])

    def _harita(self, im, x, y, w, h, t):
        dr0 = ImageDraw.Draw(im)
        self._kutu(dr0, x, y, w, h, "Üstten görünüş")
        harita = Image.new("RGB", (w - 4, h - 70), RENK["panel"]); dr = ImageDraw.Draw(harita)
        x0, x1, y0m, y1m = -9.4, 0.6, -4.2, 4.2
        k = min((w - 34) / (x1 - x0), (h - 74) / (y1m - y0m))
        cx0, cy0 = 12, 6

        def P(px, py):
            return cx0 + (px - x0) * k, cy0 + (y1m - py) * k
        for r in (4, 6, 8):
            a, b = P(ORTA[0] - r, ORTA[1] + r), P(ORTA[0] + r, ORTA[1] - r)
            dr.arc((*a, *b), -90, 90, fill=RENK["cizgi"], width=1)
            tx, ty = P(ORTA[0] + r, ORTA[1])
            dr.text((tx + 4, ty - 10), f"{r} m", font=font(15), fill=RENK["soluk"])
        dr.line((*P(X1, Y1), *P(X2, Y2)), fill=RENK["cizgi"], width=2)
        p_g = [P(q[0], q[1]) for ti, q in self.iz_g if t - ti < 6]
        p_o = [P(q[0], q[1]) for ti, q in self.iz_o if t - ti < 6]
        if len(p_g) > 1:
            dr.line(p_g, fill=RENK["mavi"], width=2)
        if len(p_o) > 1:
            dr.line(p_o, fill=RENK["turuncu"], width=2)
        if self.iz_o:
            o = self.iz_o[-1][1]
            for xs, ys in ((X1, Y1), (X2, Y2)):
                dr.line((*P(xs, ys), *P(o[0], o[1])), fill=RENK["sari"], width=2)
            ox, oy = P(o[0], o[1]); dr.ellipse((ox - 6, oy - 6, ox + 6, oy + 6), fill=RENK["turuncu"])
        for n, (xs, ys) in enumerate(((X1, Y1), (X2, Y2))):
            sx, sy = P(xs, ys); dr.rectangle((sx - 7, sy - 7, sx + 7, sy + 7), fill=RENK["kirmizi"])
            dr.text((sx - 40, sy + (10 if ys < 0 else -30)), f"ist{n + 1}", font=font(17, True), fill=RENK["yazi"])
        im.paste(harita, (x + 2, y + 36))
        dr = dr0
        dr.text((x + 14, y + h - 30), "— gerçek iz   — ölçülen iz   — bakış ışınları", font=font(16),
                fill=RENK["soluk"])
        dr.text((x + 14, y + h - 30), "—", font=font(16, True), fill=RENK["mavi"])
        dr.text((x + 14 + dr.textlength("— gerçek iz   ", font=font(16)), y + h - 30), "—", font=font(16, True),
                fill=RENK["turuncu"])
        dr.text((x + 14 + dr.textlength("— gerçek iz   — ölçülen iz   ", font=font(16)), y + h - 30), "—",
                font=font(16, True), fill=RENK["sari"])

    def _konum(self, dr, x, y, w, h, t):
        self._kutu(dr, x, y, w, h, "Hedef konumu (üçgenleme)")
        if not self.iz_o:
            dr.text((x + 20, y + 60), "hedef aranıyor…", font=font(28, True), fill=RENK["turuncu"])
            return
        o = self.iz_o[-1][1]; g = self.iz_g[-1][1]
        Z = float(np.linalg.norm(o - ORTA))
        for i, (et, v) in enumerate((("X", o[0]), ("Y", o[1]), ("Z", o[2]))):
            dr.text((x + 20, y + 46 + i * 52), f"{et}", font=font(30, True), fill=RENK["soluk"])
            dr.text((x + 60, y + 44 + i * 52), f"{v:+7.3f} m", font=font(36, True), fill=RENK["yazi"])
        dr.text((x + 300, y + 50), "bazın ortasına", font=font(18), fill=RENK["soluk"])
        dr.text((x + 300, y + 74), f"{Z:5.2f} m", font=font(40, True), fill=RENK["sari"])
        if len(self.iz_o) > 6:
            (t0, a), (t1, b) = self.iz_o[-6], self.iz_o[-1]
            hiz = np.linalg.norm(b - a) / max(t1 - t0, 1e-3)
            dr.text((x + 300, y + 136), f"hız {hiz:4.2f} m/s", font=font(22), fill=RENK["yazi"])
        dr.line((x + 14, y + 214, x + w - 14, y + 214), fill=RENK["cizgi"])
        dr.text((x + 20, y + 226), "Doğrulama (simülasyonda gerçek konum biliniyor)", font=font(17), fill=RENK["soluk"])
        dr.text((x + 20, y + 256), f"gerçek  {g[0]:+7.3f}  {g[1]:+7.3f}  {g[2]:6.3f} m", font=font(20), fill=RENK["mavi"])
        e = 1000 * np.linalg.norm(o - g)
        dr.text((x + 20, y + 292), "3B konum hatası", font=font(20), fill=RENK["soluk"])
        dr.text((x + 20, y + 320), f"{e:5.1f} mm", font=font(48, True),
                fill=RENK["yesil"] if e < 20 else RENK["turuncu"])

    def _grafik_cerceve(self, dr, x, y, w, h, ust, ytik):
        gx, gy, gw, gh = x + 50, y + 40, w - 66, h - 76
        for v in ytik:
            yy = gy + gh - v / ust * gh
            dr.line((gx, yy, gx + gw, yy), fill=RENK["cizgi"])
            dr.text((gx - 36, yy - 10), f"{v:g}", font=font(15), fill=RENK["soluk"])
        dr.rectangle((gx, gy, gx + gw, gy + gh), outline=RENK["cizgi"])
        return gx, gy, gw, gh

    def _hata_zaman(self, dr, x, y, w, h, t):
        self._kutu(dr, x, y, w, h, "3B konum hatası (mm) — son 20 s")
        ust = 50.0
        gx, gy, gw, gh = self._grafik_cerceve(dr, x, y, w, h, ust, (10, 20, 30, 40))
        nk = [(gx + gw - (t - ti) / 20 * gw, gy + gh - min(e, ust) / ust * gh) for ti, _, e in self.hatalar
              if t - ti <= 20]
        if len(nk) > 1:
            dr.line(nk, fill=RENK["turuncu"], width=2)
        dr.text((gx, gy + gh + 8), "-20 s", font=font(15), fill=RENK["soluk"])
        dr.text((gx + gw - 30, gy + gh + 8), "şimdi", font=font(15), fill=RENK["soluk"])

    def _hata_mesafe(self, dr, x, y, w, h):
        self._kutu(dr, x, y, w, h, "Hata – mesafe (bu uçuş)")
        ust = 50.0
        gx, gy, gw, gh = self._grafik_cerceve(dr, x, y, w, h, ust, (10, 20, 30, 40))
        z0, z1 = 3.5, 8.75

        def P(z, e):
            return gx + (z - z0) / (z1 - z0) * gw, gy + gh - min(e, ust) / ust * gh
        for _, z, e in self.hatalar[::2]:
            px, py = P(z, e); dr.point((px, py), fill=(200, 140, 60))
        # 0,5 m kutularında RMS
        if self.hatalar:
            a = np.array([(z, e) for _, z, e in self.hatalar])
            kutu = [(zz + 0.25, math.sqrt(np.mean(a[(a[:, 0] >= zz) & (a[:, 0] < zz + 0.5), 1] ** 2)))
                    for zz in np.arange(3.5, 8.5, 0.5) if ((a[:, 0] >= zz) & (a[:, 0] < zz + 0.5)).sum() > 10]
            if len(kutu) > 1:
                dr.line([P(*k) for k in kutu], fill=RENK["sari"], width=3)
        if self.beklenen:
            dr.line([P(z, e) for z, e in self.beklenen], fill=RENK["mavi"], width=2)
        for z in (4, 5, 6, 7, 8):
            px, _ = P(z, 0); dr.text((px - 10, gy + gh + 8), f"{z} m", font=font(15), fill=RENK["soluk"])
        dr.text((gx + 8, gy + 6), "— ölçülen RMS (0,5 m kutular)", font=font(15), fill=RENK["sari"])
        dr.text((gx + 8, gy + 26), "— beklenen (Monte Carlo, AS5600)", font=font(15), fill=RENK["mavi"])

    def _istatistik(self, dr, x, y, w, h, t):
        self._kutu(dr, x, y, w, h, "İstatistik")
        k = self.k.k
        kk = k[k[:, 0] <= t]
        if len(kk) == 0:
            return
        takip = kk[kk[:, 13] == 1]
        if len(takip):
            takip = takip[takip[:, 0] >= takip[0, 0] + 1.0]      # ilk yakalama geçişi hariç
        oran = 100 * np.mean(~np.isnan(takip[:, 2])) if len(takip) else 0.0
        sapma = np.sqrt(np.nanmean((takip[:, 2] - CX) ** 2 + (takip[:, 3] - CY) ** 2)) if len(takip) else 0.0
        e = np.array([h_[2] for h_ in self.hatalar]) if self.hatalar else np.array([0.0])
        satir = [("işlenen kare", f"{len(kk) // 2}"),
                 ("üçgenlenen ölçüm", f"{len(self.hatalar)}"),
                 ("tespit oranı (takipte)", f"%{oran:5.1f}"),
                 ("görüntü merkezinden sapma (RMS)", f"{sapma:4.1f} px"),
                 ("3B hata RMS", f"{math.sqrt(np.mean(e ** 2)):5.1f} mm"),
                 ("3B hata en büyük", f"{e.max():5.1f} mm"),
                 ("açısal çözünürlük", f"{math.degrees(1 / F_PX):.4f}°/px")]
        for i, (a, b) in enumerate(satir):
            dr.text((x + 16, y + 44 + i * 38), a, font=font(19), fill=RENK["soluk"])
            dr.text((x + w - 16 - dr.textlength(b, font=font(21, True)), y + 42 + i * 38), b, font=font(21, True),
                    fill=RENK["yazi"])


# ---------------------------------------------------------------- 3B: ekran köşeleri ve izdüşüm
def ekran_koseleri(sahne):
    g = sahne.m.geom("dizustu_panel").id
    c = sahne.d.geom_xpos[g].copy(); R = sahne.d.geom_xmat[g].reshape(3, 3); s = sahne.m.geom_size[g]
    c = c + R[:, 0] * s[0]
    w, h = R[:, 1] * s[1], R[:, 2] * s[2]
    return np.array([c - w + h, c + w + h, c + w - h, c - w - h]), c, R[:, 0]


def izdusum(r, noktalar, gen, yuk):
    # sahnede iki göz kamerası var (stereo, ipd); tek görüntü ikisinin ortasından çizilir
    cam = r.scene.camera[0]
    pos = (np.array(r.scene.camera[0].pos) + np.array(r.scene.camera[1].pos)) / 2
    ileri, yukari = np.array(cam.forward), np.array(cam.up)
    sag = np.cross(ileri, yukari)
    yak, alt, ust = cam.frustum_near, cam.frustum_bottom, cam.frustum_top
    yarim = cam.frustum_width if cam.frustum_width > 0 else (ust - alt) / 2 * gen / yuk
    merkez = cam.frustum_center
    out = []
    for p in noktalar:
        v = p - pos; z = v @ ileri
        if z <= yak:
            return None
        xn, yn = (v @ sag) / z * yak, (v @ yukari) / z * yak
        out.append(((xn - (merkez - yarim)) / (2 * yarim) * gen, (ust - yn) / (ust - alt) * yuk))
    return np.float32(out)


def ekrana_yerlestir(kare, ui, koseler_px, parlaklik=0.93):
    src = np.float32([[0, 0], [UW, 0], [UW, UH], [0, UH]])
    M = cv2.getPerspectiveTransform(src, koseler_px)
    uiw = cv2.warpPerspective(np.asarray(ui), M, (kare.shape[1], kare.shape[0]), flags=cv2.INTER_AREA)
    m = cv2.warpPerspective(np.ones((UH, UW), np.float32), M, (kare.shape[1], kare.shape[0]))[..., None]
    return (kare * (1 - m) + uiw * m * parlaklik).astype(np.uint8)


# ---------------------------------------------------------------- kamera yolu
def bak_kamerasi(pos, hedef):
    v = np.asarray(hedef) - np.asarray(pos); d = np.linalg.norm(v); f = v / d
    return np.asarray(hedef), d, math.degrees(math.atan2(f[1], f[0])), math.degrees(math.asin(f[2]))


class Cekim:
    """Çekimler (başlangıç, bitiş, fonksiyon(t, p) → konum, hedef); aralarda yumuşak geçiş + el titremesi."""

    def __init__(self, ekran_c, ekran_n):
        gimbal1 = np.array([X1, Y1, ZG - 0.03])
        sahne_orta = lambda p: 0.5 * np.array([-8.0, 0, 1.4]) + 0.5 * p
        ust = np.array([0, 0, 1.0])
        self.cekimler = [
            (0.0, 2.6, lambda t, p: (gimbal1 + [0.30, -0.34, 0.10], gimbal1)),
            (5.0, 7.5, lambda t, p: (np.array([-9.6, -4.3, 2.3]), sahne_orta(p))),
            (10.0, 13.5, lambda t, p: (np.array([X2 - 0.55, Y2 + 0.38, ZG + 0.14]), p)),
            (16.0, 16.8, lambda t, p: (ekran_c + ekran_n * 1.25 + [0, 0.45, 0.35], ekran_c)),
            (19.0, 37.5, lambda t, p: (ekran_c + ekran_n * 0.40, ekran_c)),
            (41.0, 46.0, lambda t, p: (np.array([-9.65, 3.9, 2.2]), sahne_orta(p))),
        ]
        self.tam_ekran = (20.3, 37.0)        # bu aralıkta ekran kaydı (geçişler 0,8 s)
        _ = ust

    def __call__(self, t, p):
        c = self.cekimler
        for i, (a, b, f) in enumerate(c):
            if a <= t <= b or i == len(c) - 1:
                pos, hedef = f(t, p); break
            if i + 1 < len(c) and b < t < c[i + 1][0]:
                s = (t - b) / (c[i + 1][0] - b); s = s * s * (3 - 2 * s)
                p0, h0 = f(t, p); p1, h1 = c[i + 1][2](t, p)
                pos, hedef = p0 + s * (p1 - p0), h0 + s * (h1 - h0); break
        else:
            pos, hedef = c[0][2](t, p)
        # el titremesi: birkaç yavaş sinüs (1–2 cm, ~0,2°)
        sal = np.array([math.sin(1.3 * t + 0.4), math.sin(1.7 * t + 1.9), math.sin(1.1 * t + 2.7)])
        sal2 = np.array([math.sin(4.3 * t), math.sin(5.1 * t + 1.0), math.sin(3.7 * t + 2.0)])
        olcek = 0.35 if self.tam_ekran[0] - 2 < t < self.tam_ekran[1] + 2 else 1.0
        return pos + olcek * (0.008 * sal + 0.0015 * sal2), np.asarray(hedef) + olcek * 0.004 * sal[::-1]


# ---------------------------------------------------------------- kayıt üstü işaretler
def kayit_isareti(im, t, tv):
    dr = ImageDraw.Draw(im, "RGBA")
    if int(tv * 2) % 2 == 0:
        dr.ellipse((30, 30, 52, 52), fill=(235, 40, 40))
    dr.text((62, 26), f"KAYIT  {int(tv) // 60:02d}:{int(tv) % 60:02d}", font=font(26, True), fill=(255, 255, 255))
    s = "BEY-STAR · MuJoCo fizik simülasyonu"
    dr.text((W - 30 - dr.textlength(s, font=font(22)), H - 48), s, font=font(22), fill=(255, 255, 255, 200))
    return im


def kare_uret(sahne, kayit, ui, cekim, tv):
    t = min(tv, kayit.sure - 0.01)
    p = sahne.kur_durum(kayit, t)
    gozler = [sahne.kamera_gozu(ad) for ad in ISTASYONLAR]
    arayuz = ui.ciz(t, gozler)
    pos, hedef = cekim(tv, p)
    bak, uz, az, el = bak_kamerasi(pos, hedef)
    kare = sahne.serbest(sahne.buyuk, bak, uz, az, el)
    kos, _, _ = ekran_koseleri(sahne)
    px = izdusum(sahne.buyuk, kos, W, H)
    if px is not None:
        kare = ekrana_yerlestir(kare, arayuz, px)
    a, b = cekim.tam_ekran
    if a - 0.8 < tv < b + 0.8:
        tam = Image.new("RGB", (W, H), (8, 10, 14)); tam.paste(arayuz, ((W - UW) // 2, 0))
        s = np.clip(min((tv - (a - 0.8)) / 0.8, (b + 0.8 - tv) / 0.8), 0, 1)
        kare = (kare * (1 - s) + np.asarray(tam) * s).astype(np.uint8)
    im = Image.fromarray(kare)
    son = kayit.sure
    if tv > son - 1.0:                                  # sona doğru karar
        im = Image.fromarray((np.asarray(im) * max(0.0, (son - tv))).astype(np.uint8))
    if a - 0.4 < tv < b + 0.4 or tv >= son - 0.6:
        return im
    return kayit_isareti(im, t, tv)


def main(senaryo="uzak", deneme=False):
    kayit = Kayit(senaryo)
    sahne = Sahne()
    sahne.kur_durum(kayit, 0.0)
    _, ekran_c, ekran_n = ekran_koseleri(sahne)
    cekim = Cekim(ekran_c, ekran_n)
    ui = Arayuz(kayit)
    if deneme:
        for tv in (1.5, 6.0, 12.0, 16.5, 19.0, 28.0, 43.0):
            Arayuz.__init__(ui, kayit)
            kare_uret(sahne, kayit, ui, cekim, tv).save(KAYIT / f"calisma_deneme_{tv:04.1f}.png")
            print("deneme", tv, flush=True)
        return
    yaz = imageio.get_writer(KAYIT / f"calisma_{senaryo}.mp4", fps=FPS, codec="libx264", quality=8,
                             macro_block_size=8)
    n = int(kayit.sure * FPS)
    for i in range(n):
        yaz.append_data(np.asarray(kare_uret(sahne, kayit, ui, cekim, i / FPS)))
        if i % 150 == 0:
            print(f"{i / FPS:5.1f} / {kayit.sure:.0f} s", flush=True)
    yaz.close()
    print("kaydedildi:", KAYIT / f"calisma_{senaryo}.mp4")


if __name__ == "__main__":
    arg = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(*(arg[:1] or ["uzak"]), deneme="--deneme" in sys.argv)
