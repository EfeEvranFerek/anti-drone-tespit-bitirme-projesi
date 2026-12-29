"""Tanıtım videosu: parça turu (parlatma + oklu etiketler) → sistem çalışırken → dizüstü ekranı → kapanış.

Parlatma: vurgulanan parçalar geçici olarak eflatuna boyanıp sahne bir kez daha çizilir; iki görüntü
arasında değişen pikseller parçanın GÖRÜNEN kısmıdır; üstüne nabız gibi atan ışıltı, iç renk ve dış çizgi çizilir. Etiket kayarak gelir,
ok parçanın görünen kısmının ortasına uzanır. Etiketlerde Kaşifler talep formundaki kalem numaraları var.

Veri: simülasyon kayıtları (video_sunum.Kayit), senaryo 'uzak'. Dizüstü arayüzü video_calisma.Arayuz.

Çalıştırma:  python video_tanitim.py [--deneme]   → kayitlar/tanitim.mp4 (1920×1080, 30 fps, ~90 s)
"""
import math
import sys

import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from sinif import ISTASYONLAR, MASA
from video_calisma import UH, UW, Arayuz, bak_kamerasi, ekran_koseleri, ekrana_yerlestir, izdusum
from video_sunum import KAYIT, FPS, H, W, X1, X2, Y1, Y2, ZG, Kayit, Sahne, font

SENARYO = "uzak"
VURGU = np.array([60, 200, 255], np.float32)      # parlatma rengi (camgöbeği)
KUTU_GRUBU = 5                                     # elektronik kutusu: segmentasyonda gizlenir
GOVDE_GRUBU = 4                                    # PETG gövde: röntgen duraklarında yarı saydam + gizli


def pg(*onekler):
    """ist1 geom adları: verilen öneklerle başlayanlar."""
    return ("ist1_",) + onekler


# ---------------------------------------------------------------- parça turu
# her durak: ad, geom önekleri (ist1_ sonrası) ya da tendon adları, başlık, alt yazı, kalem, kadraj
DURAKLAR = [
    dict(ad="sehpa", g=["sehpa_bas", "bacak", "ayak", "vida58"], kalem="Kalem 14",
         baslik="Bosch BT 160 sehpa", alt="4,1 kg · istasyonu sabit tutar (0,02° dönme = 1 piksel)",
         kadraj=lambda s: ((X1 - 0.05, Y1, 0.75), 2.7, 150, 172, -6)),
    dict(ad="kamera", g=["kamera_kart", "lens", "lens_yuva", "lens_cam"], kalem="Kalem 1 · 37",
         baslik="Arducam B0332 + 8 mm M12 lens", alt="OV9281 mono global shutter · 1280×800 · dış tetik · 0,0215°/piksel",
         kadraj=lambda s: (s.geom_poz("ist1_lens"), 0.36, s.kamera_onu() - 30, s.kamera_onu() + 20, -6)),
    dict(ad="motor", g=["motor_pan", "motor_tilt"], kalem="Kalem 4 · 5",
         baslik="2× NEMA 17 (17HS3401) + TMC2209", alt="pan ve tilt ekseni · 1,8° adım · 1/16 mikroadım, sessiz sürüş",
         kadraj=lambda s: ((X1, Y1, ZG - 0.08), 0.62, 300, 335, -14)),
    dict(ad="kayis", g=["k20_", "k60_", "kayis_"], kalem="Kalem 7 · 8 · 33",
         baslik="GT2 kasnaklar (20/60 diş) + kapalı kayış", alt="1:3 redüksiyon · açısal çözünürlük ve tork 3 kat",
         kadraj=lambda s: ((X1 - 0.02, Y1, ZG - 0.08), 0.52, 325, 355, -16), rontgen=True),
    dict(ad="rulman", g=["rulman_", "mil_", "kel_"], kalem="Kalem 9 · 10 · 20",
         baslik="8 mm mil · 608ZZ rulman · mil kelepçesi", alt="her eksen iki rulman arasında, eksenel boşluksuz",
         kadraj=lambda s: ((X1, Y1, ZG - 0.09), 0.50, 25, 55, -10), rontgen=True),
    dict(ad="enkoder", g=["enk_pan_", "enk_tilt_", "miknatis_"], kalem="Kalem 6",
         baslik="AS5600 manyetik enkoder", alt="eksenin gerçek açısı · 12 bit (0,088°) + LUT · çıkış milinde",
         kadraj=lambda s: ((X1, Y1, ZG - 0.09), 0.50, 55, 90, -14), rontgen=True),
    dict(ad="petg", g=["taban", "kule_", "kopru", "altblok", "ayakcik", "catal_", "kol", "braket_", "enk_tutucu",
                       "enk_ayak", "besik"], kalem="Kalem 11 · 12 · 13",
         baslik="PETG / PETG-CF baskı gövde", alt="iki P1S'te basılır · karbon fiber için sertleştirilmiş nozul",
         kadraj=lambda s: ((X1, Y1, ZG - 0.07), 0.72, 125, 170, -12)),
    dict(ad="elektronik", g=["nucleo", "pertinaks", "tmc", "kond", "klemens", "diyot"], kalem="Kalem 3 · 5 · 16 · 27",
         baslik="NUCLEO-F446RE + 2× TMC2209", alt="1 kHz kontrol döngüsü · kamera tetiği · motor sürüşü",
         kadraj=lambda s: (s.geom_poz("ist1_ekutu"), 0.48, -25, 12, -8), kutu_ac=True),
    dict(ad="guvenlik", g=["acil_", "sigorta", "adaptor"], kalem="Kalem 15 · 38–41",
         baslik="12 V adaptör · 2 A sigorta · acil stop", alt="tek hamlede motor gücü kesilir · ters bağlantı koruması",
         kadraj=lambda s: ((X1 - 0.40, Y1 + 0.04, 0.58), 1.30, 10, 30, -6)),
    dict(ad="kablo", t=["tetik_cat6", "tetik_ist1", "ist1_kamera_uzatma", "ist2_kamera_uzatma"],
         kalem="Kalem 2 · 22 · 32", baslik="Cat6 tetik hattı + 5 m aktif USB",
         alt="iki kameraya aynı anda tetik · istasyonlar 5 m arayla",
         kadraj=lambda s: ((-8.6, 0, 0.35), 4.6, 212, 232, -28), capa=lambda s: s.site_poz("cat6_yer1", "cat6_yer2")),
    dict(ad="dizustu", g=None, gl=["dizustu_", "hub"], kalem="Kalem 31",
         baslik="Dizüstü + USB hub", alt="tespit · takip komutları · üçgenleme",
         kadraj=lambda s: ((MASA[0], MASA[1], 0.85), 1.05, 188, 206, -22)),
]
ODAK_A = 5.0                                       # alan derinliği: bulanıklık σ (px) = A·|1/d − 1/odak|
PERVANE_DEVIR = 5.7                                # pervanelerin görünen dönüşü (tur/s; 30 fps'te akıcı)
KISA = "--kisa" in sys.argv                        # ~62 s'lik kısa sürüm (5 dk'lık sunum için)
if KISA:
    BASLIK_BIT, GIRIS, KART_S, DURAK_S = 2.6, 4.4, 1.8, 3.0
    S_CALISMA, S_YAKLASMA, S_EKRAN, S_CIKIS, S_KAPANIS = 6.0, 3.0, 9.0, 3.0, 4.0
else:
    BASLIK_BIT, GIRIS, KART_S, DURAK_S = 3.6, 6.0, 2.4, 4.6   # açılış başlığı, 1. bölüm kartı, kart süresi
    S_CALISMA, S_YAKLASMA, S_EKRAN, S_CIKIS, S_KAPANIS = 9.0, 4.0, 15.0, 4.0, 6.0
TUR_BIT = GIRIS + DURAK_S * len(DURAKLAR)         # ~54,6 s (kısa: ~37 s)
CALISMA_BIT = TUR_BIT + S_CALISMA                  # geniş görünüm, ışınlar, canlı etiketler
EKRAN_GIRIS = CALISMA_BIT + S_YAKLASMA             # masaya yaklaşma
EKRAN_BIT = EKRAN_GIRIS + S_EKRAN                  # ekran kaydı
CIKIS_BIT = EKRAN_BIT + S_CIKIS
SON = CIKIS_BIT + S_KAPANIS                        # kapanış kartı


def sim_zamani(tv, sure):
    """Video zamanı → simülasyon zamanı: parça turunda yavaş, sonra gerçeğe yakın."""
    noktalar = [(0, 0.0), (TUR_BIT, 16.0), (CIKIS_BIT, sure - 0.05), (SON, sure - 0.05)]
    xs, ys = zip(*noktalar)
    return float(np.interp(tv, xs, ys))


# ---------------------------------------------------------------- sahne eklentileri
class TanitimSahnesi(Sahne):
    def __init__(self):
        super().__init__()
        m = self.m
        self.kutu_id = m.geom("ist1_ekutu").id
        m.geom_group[self.kutu_id] = KUTU_GRUBU
        self.kutu_rgba = m.geom_rgba[self.kutu_id].copy()
        self.opt.geomgroup[KUTU_GRUBU] = 1
        self.tendon_rgba = m.tendon_rgba.copy(); self.tendon_w = m.tendon_width.copy()
        adlar = [m.geom(i).name for i in range(m.ngeom)]
        self.adlar = adlar
        govde = next(d for d in DURAKLAR if d["ad"] == "petg")
        self.govde_ids = np.array(self.geomlar(govde), int)
        m.geom_group[self.govde_ids] = GOVDE_GRUBU
        self.govde_rgba = m.geom_rgba[self.govde_ids].copy()
        self.opt.geomgroup[GOVDE_GRUBU] = 1
        self.animasyon_hazirla()

    def geomlar(self, durak):
        if durak.get("gl"):
            return [i for i, a in enumerate(self.adlar) if any(a.startswith(o) for o in durak["gl"])]
        if not durak.get("g"):
            return []
        return [i for i, a in enumerate(self.adlar) if a.startswith("ist1_") and
                any(a[5:].startswith(o) for o in durak["g"]) and i != self.kutu_id]

    def geom_poz(self, ad):
        return self.d.geom_xpos[self.m.geom(ad).id].copy()

    def site_poz(self, *adlar):
        return np.mean([self.d.site_xpos[self.m.site(a).id] for a in adlar], axis=0)

    def kamera_onu(self):
        """Kamera lensine önden bakan azimut (°)."""
        f = self.d.xmat[self.m.body("ist1_tilt").id].reshape(3, 3)[:, 0]
        return math.degrees(math.atan2(-f[1], -f[0]))

    def animasyon_hazirla(self):
        """Dönen görseller: pervane kanatları ve motor kasnağındaki işaretler."""
        m = self.m
        self.kanat = [(m.geom(f"drone_kanat{n}{h}").id, (+1, -1, +1, -1)[n]) for n in range(4) for h in "ab"]
        self.kanat_q0 = {g: m.geom_quat[g].copy() for g, _ in self.kanat}
        self.isaret = []
        for j, (ad, ek) in enumerate((("ist1", "pan"), ("ist1", "tilt"), ("ist2", "pan"), ("ist2", "tilt"))):
            g = m.geom(f"{ad}_k20_{ek}_isaret").id
            c = m.geom_pos[m.geom(f"{ad}_k20_{ek}_dis").id].copy()
            self.isaret.append((g, j, c, np.array([0, 0, 1.0]) if ek == "pan" else np.array([0, 1.0, 0]),
                                m.geom_pos[g].copy(), m.geom_quat[g].copy()))

    def animasyon(self, tv, eksen_acilari):
        """Pervaneler döner; motor kasnağı (20 diş) ekseni 3 katı açıyla döner (kayış 1:3)."""
        q = np.zeros(4)
        for g, yon in self.kanat:
            mujoco.mju_axisAngle2Quat(q, np.array([0, 0, 1.0]), yon * 2 * math.pi * PERVANE_DEVIR * tv)
            mujoco.mju_mulQuat(self.m.geom_quat[g], q, self.kanat_q0[g])
        R = np.zeros(9)
        for g, j, c, eks, p0, q0 in self.isaret:
            aci = 3.0 * eksen_acilari[j]
            mujoco.mju_axisAngle2Quat(q, eks, aci)
            mujoco.mju_quat2Mat(R, q)
            self.m.geom_pos[g] = c + R.reshape(3, 3) @ (p0 - c)
            mujoco.mju_mulQuat(self.m.geom_quat[g], q, q0)

    def derinlik(self, bak, uz, az, el):
        kam = mujoco.MjvCamera(); kam.lookat[:] = bak; kam.distance, kam.azimuth, kam.elevation = uz, az, el
        self.buyuk.enable_depth_rendering()
        self.buyuk.update_scene(self.d, kam, scene_option=self.opt)
        d = self.buyuk.render().copy()
        self.buyuk.disable_depth_rendering()
        return d

    def ciz(self, bak, uz, az, el, isinlar=()):
        return self.serbest(self.buyuk, bak, uz, az, el, isinlar)

    def maske(self, kare, bak, uz, az, el, ids, govde_gorunur=True):
        """Vurgulanan parçaların görünen pikselleri: parçalar saf eflatuna boyanıp sahne yeniden çizilir,
        normal kareden belirgin farklı çıkan pikseller maskedir (önünde başka parça varsa o piksel değişmez)."""
        if not ids:
            return None
        rgba = self.m.geom_rgba.copy()
        self.m.geom_rgba[ids] = [1.0, 0.0, 1.0, 1.0]
        if not govde_gorunur:
            self.m.geom_rgba[self.govde_ids, 3] = 0.0
        boyali = self.serbest(self.buyuk, bak, uz, az, el).astype(np.int16)
        self.m.geom_rgba[:] = rgba
        k = kare.astype(np.int16)
        # eflatun: kırmızı ve mavi yükselir, yeşil düşer
        fark = (boyali[..., 0] - k[..., 0]) + (boyali[..., 2] - k[..., 2]) - 2 * (boyali[..., 1] - k[..., 1])
        eflatun = (boyali[..., 1] < 0.6 * np.minimum(boyali[..., 0], boyali[..., 2]) + 8)
        return (fark > 60) & eflatun


# ---------------------------------------------------------------- efektler
def yumusak(s):
    s = min(max(s, 0.0), 1.0)
    return s * s * (3 - 2 * s)


def parlat(kare, maske, guc):
    if maske is None or not maske.any() or guc <= 0:
        return kare
    k = kare.astype(np.float32)
    m8 = maske.astype(np.uint8)
    dis = cv2.dilate(m8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    cizgi = (dis > 0) & ~maske
    hale = cv2.GaussianBlur(cv2.dilate(m8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))).astype(np.float32),
                            (0, 0), 14)
    k += hale[..., None] * VURGU * 0.55 * guc
    k[maske] = k[maske] * (1 - 0.38 * guc) + VURGU * 0.38 * guc
    k[cizgi] = k[cizgi] * (1 - 0.9 * guc) + np.array([230, 250, 255]) * 0.9 * guc
    return np.clip(k, 0, 255).astype(np.uint8)


def etiket_yeri(capa):
    """Etiketin köşesi (sol mu, üst mü): parçanın karşı tarafı. Durak başında bir kez seçilir."""
    return (capa is None or capa[0] > W * 0.5), (capa is None or capa[1] > H * 0.45)


def etiket_ok(kare, capa, durak, ilerleme, yer):
    """Etiket kutusu kayarak gelir; ok kutudan parçaya doğru uzar. ilerleme 0→1 (çıkışta 1→0).
    yer: (sol, üst) — durak boyunca sabit; her karede yeniden seçilirse parça ekranın ortasındayken
    etiket iki yana atlar."""
    if ilerleme <= 0:
        return kare
    im = Image.fromarray(kare); dr = ImageDraw.Draw(im, "RGBA")
    f1, f2, f3 = font(40, True), font(25), font(22, True)
    w = max(dr.textlength(durak["baslik"], font=f1), dr.textlength(durak["alt"], font=f2)) + 70
    h = 150
    sol, ust = yer
    x = 70 if sol else W - 70 - w
    y = 120 if ust else H - 120 - h
    a_kutu = yumusak(ilerleme / 0.4)
    kay = (1 - a_kutu) * (-60 if sol else 60)
    x += kay
    al = int(225 * a_kutu)
    dr.rounded_rectangle((x, y, x + w, y + h), 16, fill=(12, 16, 24, al))
    dr.rounded_rectangle((x, y, x + 10, y + h), 5, fill=(*VURGU.astype(int), al))
    dr.text((x + 34, y + 18), durak["kalem"], font=f3, fill=(*VURGU.astype(int), int(255 * a_kutu)))
    dr.text((x + 34, y + 50), durak["baslik"], font=f1, fill=(255, 255, 255, int(255 * a_kutu)))
    dr.text((x + 34, y + 104), durak["alt"], font=f2, fill=(205, 212, 225, int(255 * a_kutu)))
    out = np.asarray(im).copy()
    a_ok = yumusak((ilerleme - 0.3) / 0.45)
    if capa is not None and a_ok > 0:
        bas = np.array([x + w if sol else x, y + h / 2 if abs(capa[1] - (y + h / 2)) < 400 else
                        (y + h if capa[1] > y else y)], float)
        if sol:
            bas = np.array([x + w, y + h * 0.75])
        else:
            bas = np.array([x, y + h * 0.75])
        uc = bas + (np.asarray(capa) - bas) * a_ok
        v = uc - bas; L = np.linalg.norm(v)
        if L > 30:
            uc2 = uc - v / L * 14                         # parçanın üstüne değil, hemen önüne
            cv2.line(out, tuple(int(c) for c in bas), tuple(int(c) for c in uc2), (255, 255, 255), 4, cv2.LINE_AA)
            cv2.arrowedLine(out, tuple(int(c) for c in bas + (uc2 - bas) * 0.85), tuple(int(c) for c in uc2),
                            (255, 255, 255), 4, cv2.LINE_AA, tipLength=0.6 if L < 120 else 0.25)
            cv2.circle(out, tuple(int(c) for c in capa), 9, tuple(int(c) for c in VURGU), 3, cv2.LINE_AA)
    return out


def isaret_etiketi(kare, nokta_px, metin, renk):
    if nokta_px is None:
        return kare
    im = Image.fromarray(kare); dr = ImageDraw.Draw(im, "RGBA")
    x, y = nokta_px
    f = font(22, True); w = dr.textlength(metin, font=f) + 24
    bx, by = x + 26, y - 74
    dr.line((x, y, bx, by + 34), fill=(*renk, 230), width=3)
    dr.rounded_rectangle((bx, by, bx + w, by + 36), 10, fill=(12, 16, 24, 210), outline=(*renk, 255), width=2)
    dr.text((bx + 12, by + 6), metin, font=f, fill=(255, 255, 255))
    dr.ellipse((x - 5, y - 5, x + 5, y + 5), fill=(*renk, 255))
    return np.asarray(im)


def baslik_karti(kare, a, satirlar):
    im = Image.fromarray(kare); dr = ImageDraw.Draw(im, "RGBA")
    dr.rectangle((0, 0, W, H), fill=(8, 11, 18, int(175 * a)))
    y = H / 2 - sum(s[1] + 22 for s in satirlar) / 2
    for metin, boy, kalin, renk in satirlar:
        f = font(boy, kalin); w = dr.textlength(metin, font=f)
        dr.text(((W - w) / 2, y), metin, font=f, fill=(*renk, int(255 * a)))
        y += boy + 22
    return np.asarray(im)


def alan_derinligi(kare, derinlik, odak, guc):
    """Odak uzaklığından uzak/yakın pikseller bulanıklaşır (bulanıklık çemberi ~ |1/d − 1/odak|)."""
    if guc <= 0.01:
        return kare
    seviye = [0.0, 2.5, 5.0, 9.0]
    sig = np.clip(ODAK_A * np.abs(1 / np.maximum(derinlik, 0.05) - 1 / odak), 0, seviye[-1]) * guc
    k = kare.astype(np.float32)
    katman = [k]
    for sg in seviye[1:]:
        kucuk = cv2.resize(k, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
        katman.append(cv2.resize(cv2.GaussianBlur(kucuk, (0, 0), sg / 2), (W, H), interpolation=cv2.INTER_LINEAR))
    yer = np.interp(sig, seviye, np.arange(len(seviye)))
    i0 = np.floor(yer).astype(int); w = (yer - i0)[..., None]
    i1 = np.minimum(i0 + 1, len(seviye) - 1)
    yigin = np.stack(katman)
    rr, cc = np.indices(sig.shape)
    out = yigin[i0, rr, cc] * (1 - w) + yigin[i1, rr, cc] * w
    return np.clip(out, 0, 255).astype(np.uint8)


def bolum_karti(kare, a, no, baslik, alt):
    """Bölüm geçiş kartı: sol altta numara + başlık, soldan kayarak gelir."""
    if a <= 0:
        return kare
    # yazı boyunca koyu, sonra sağa doğru yumuşakça açılan bant (piksel piksel geçiş)
    x = np.arange(W, dtype=np.float32)
    koyu = np.where(x < 820, 1.0, np.clip(1 - (x - 820) / 480, 0, 1) ** 1.5) * 0.84 * a
    k = kare.astype(np.float32)
    k[H - 330:H - 50] = k[H - 330:H - 50] * (1 - koyu[None, :, None]) + np.array([8, 11, 18]) * koyu[None, :, None]
    im = Image.fromarray(k.astype(np.uint8)); dr = ImageDraw.Draw(im, "RGBA")
    kay = (1 - a) * -120
    al = int(255 * a)
    dr.text((80 + kay, H - 318), f"{no:02d}", font=font(130, True), fill=(*VURGU.astype(int), al))
    dr.rectangle((80 + kay, H - 168, 80 + kay + 90 * a, H - 162), fill=(*VURGU.astype(int), al))
    dr.text((80 + kay, H - 150), baslik, font=font(54, True), fill=(255, 255, 255, al))
    dr.text((82 + kay, H - 86), alt, font=font(28), fill=(205, 212, 225, al))
    return np.asarray(im)


BOLUMLER = [  # (zaman çizelgesindeki başlangıç adı, no, başlık, alt yazı)
    ("tur", 1, "Donanım", "Talep ettiğimiz parçalar sistemde nerede, ne işe yarıyor?"),
    ("calisma", 2, "Çalışırken", "İki istasyon drone'u kendi başına arıyor, buluyor, izliyor"),
    ("ekran", 3, "Yazılım", "Dizüstünde tespit, takip ve üçgenleme — canlı"),
]


def filigran(kare):
    im = Image.fromarray(kare); dr = ImageDraw.Draw(im, "RGBA")
    s = "BEY-STAR · MuJoCo fizik simülasyonu"
    dr.text((W - 30 - dr.textlength(s, font=font(22)), H - 46), s, font=font(22), fill=(255, 255, 255, 190))
    return np.asarray(im)


# ---------------------------------------------------------------- kare üretimi
class Video:
    def __init__(self):
        self.k = Kayit(SENARYO)
        self.s = TanitimSahnesi()
        self.s.kur_durum(self.k, 0.0)
        _, self.ekran_c, self.ekran_n = ekran_koseleri(self.s)
        self.ui = Arayuz(self.k)
        self.orta = np.array([(X1 + X2) / 2, (Y1 + Y2) / 2, 1.4])
        self.etiket_yerleri = {}           # durak adı → (sol, üst), ilk görünüşte seçilir

    def durak_kamerasi(self, i, u):
        """i. durağın kadrajı, u ∈ [0,1] durak içi ilerleme (azimut yavaşça döner)."""
        bak, uz, az0, az1, el = DURAKLAR[i]["kadraj"](self.s)
        az = az0 + (az1 - az0) * u
        uz = uz * (1.04 - 0.08 * u)
        return np.asarray(bak, float), uz, az, el

    def genis(self, tv, p):
        u = yumusak((tv - TUR_BIT) / (CALISMA_BIT - TUR_BIT))
        # sınıfın arka köşesinden diğer köşesine kayan kamera: iki istasyon ve drone hep kadrajda
        pos = np.array([-9.7, -4.6, 2.5]) * (1 - u) + np.array([-9.45, -4.35, 2.85]) * u
        return bak_kamerasi(pos, 0.75 * np.array([-6.0, 0, 1.0]) + 0.25 * p)

    def ekran_kamerasi(self, tv):
        u = yumusak((tv - CALISMA_BIT) / (EKRAN_GIRIS - CALISMA_BIT))
        uzak = self.ekran_c + self.ekran_n * 1.3 + [0, 0.5, 0.4]
        yakin = self.ekran_c + self.ekran_n * 0.40
        return bak_kamerasi(uzak * (1 - u) + yakin * u, self.ekran_c)

    def kamera(self, tv, p):
        if tv < GIRIS:                                           # açılış: sınıfın etrafında dönüş
            u = tv / GIRIS
            return np.array([-5.5, 0, 1.2]), 12.5 - 1.0 * u, 20 + 25 * u, -26
        if tv < TUR_BIT:
            i = int((tv - GIRIS) // DURAK_S); u = ((tv - GIRIS) % DURAK_S) / DURAK_S
            k = self.durak_kamerasi(i, u)
            gecis = 0.18                                          # durak başında önceki kadrajdan geçiş
            if u < gecis:
                onceki = self.durak_kamerasi(i - 1, 1.0) if i > 0 else (np.array([-5.5, 0, 1.2]), 11.5, 45, -26)
                s = yumusak(u / gecis)
                daz = (k[2] - onceki[2] + 180) % 360 - 180
                return (onceki[0] + s * (k[0] - onceki[0]), onceki[1] * (k[1] / onceki[1]) ** s,
                        onceki[2] + s * daz, onceki[3] + s * (k[3] - onceki[3]))
            return k
        if tv < CALISMA_BIT:
            # tur bitişinden geniş görünüme geçiş
            g = self.genis(tv, p)
            s = yumusak((tv - TUR_BIT) / 1.5)
            if s < 1:
                d = self.durak_kamerasi(len(DURAKLAR) - 1, 1.0)
                daz = (g[2] - d[2] + 180) % 360 - 180
                return (d[0] + s * (g[0] - d[0]), d[1] * (g[1] / d[1]) ** s, d[2] + s * daz, d[3] + s * (g[3] - d[3]))
            return g
        if tv < EKRAN_GIRIS:
            e = self.ekran_kamerasi(tv)
            s = yumusak((tv - CALISMA_BIT) / 1.2)
            if s < 1:
                g = self.genis(CALISMA_BIT, p)
                daz = (e[2] - g[2] + 180) % 360 - 180
                return (g[0] + s * (e[0] - g[0]), g[1] * (e[1] / g[1]) ** s, g[2] + s * daz, g[3] + s * (e[3] - g[3]))
            return e
        if tv < EKRAN_BIT:
            return self.ekran_kamerasi(EKRAN_GIRIS)
        u = yumusak((tv - EKRAN_BIT) / (CIKIS_BIT - EKRAN_BIT))
        e = bak_kamerasi(self.ekran_c + self.ekran_n * 0.40, self.ekran_c)
        g = bak_kamerasi(np.array([-9.7, 3.8, 2.4]), 0.5 * self.orta + 0.5 * p)
        daz = (g[2] - e[2] + 180) % 360 - 180
        return (e[0] + u * (g[0] - e[0]), e[1] * (g[1] / e[1]) ** u, e[2] + u * daz, e[3] + u * (g[3] - e[3]))

    def kare(self, tv):
        s, k = self.s, self.k
        t = sim_zamani(tv, k.sure)
        s.animasyon(tv, k.gimbal(t))
        p = s.kur_durum(k, t)
        bak, uz, az, el = self.kamera(tv, p)

        # tur sırasında: vurgulanan parça, kutu kapağı, tendonlar
        durak, u = None, 0.0
        if GIRIS <= tv < TUR_BIT:
            i = int((tv - GIRIS) // DURAK_S); u = ((tv - GIRIS) % DURAK_S) / DURAK_S; durak = DURAKLAR[i]
        ac = 0.0
        if durak is not None and durak.get("kutu_ac"):
            ac = yumusak(u / 0.25) * yumusak((1 - u) / 0.12)
        s.m.geom_rgba[s.kutu_id] = s.kutu_rgba * [1, 1, 1, 1 - 0.85 * ac]
        s.m.tendon_rgba[:] = s.tendon_rgba; s.m.tendon_width[:] = s.tendon_w
        rontgen = 0.0
        if durak is not None and durak.get("rontgen"):
            rontgen = yumusak(u / 0.2) * yumusak((1 - u) / 0.12)
        s.m.geom_rgba[s.govde_ids] = s.govde_rgba * [1, 1, 1, 1 - 0.78 * rontgen]
        guc = 0.0
        if durak is not None:
            guc = yumusak((u - 0.12) / 0.15) * yumusak((1 - u) / 0.1) * (0.75 + 0.25 * math.sin(2 * math.pi * 1.3 * tv))
            for tn in durak.get("t", []):
                j = s.m.tendon(tn).id
                s.m.tendon_rgba[j] = np.array([*(VURGU / 255), 1]) * guc + s.tendon_rgba[j] * (1 - guc)
                s.m.tendon_width[j] = s.tendon_w[j] * (1 + 1.6 * guc)

        isinlar = []
        if tv >= TUR_BIT:
            for n, ad in enumerate(ISTASYONLAR):
                r = k.kare(t, n)
                if r is not None and r[13] == 1:
                    isinlar.append((s.kamera_konumu(ad), p))
        kare = s.ciz(bak, uz, az, el, isinlar)
        odak_guc = 0.0
        if durak is not None:
            odak_guc = yumusak(u / 0.15) * yumusak((1 - u) / 0.15)
        derinlik = s.derinlik(bak, uz, az, el) if odak_guc > 0.01 else None
        maske = None
        if durak is not None and guc > 0:
            maske = s.maske(kare, bak, uz, az, el, s.geomlar(durak),
                            govde_gorunur=not durak.get("rontgen") or durak["ad"] == "petg")

        # dizüstü ekranına canlı arayüz
        kos, _, _ = ekran_koseleri(s)
        px = izdusum(s.buyuk, kos, W, H)
        arayuz = None
        if px is not None and (px[:, 0].max() > 0 and px[:, 0].min() < W and px[:, 1].max() > 0 and px[:, 1].min() < H):
            arayuz = self.ui.ciz(t, [s.kamera_gozu(a) for a in ISTASYONLAR])
            kare = ekrana_yerlestir(kare, arayuz, px)

        if derinlik is not None:
            kare = alan_derinligi(kare, derinlik, uz, odak_guc)
        if durak is not None:
            kare = parlat(kare, maske, guc)
            capa = None
            if durak.get("capa"):
                c = izdusum(s.buyuk, [durak["capa"](s)], W, H)
                capa = None if c is None else c[0]
            elif maske is not None and maske.any():
                ys, xs = np.nonzero(maske)
                i0 = np.argmin((xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2)   # parçanın üstündeki nokta
                capa = (float(xs[i0]), float(ys[i0]))
            ilerleme = min(yumusak((u - 0.15) / 0.25), yumusak((1 - u) / 0.1))
            if durak["ad"] not in self.etiket_yerleri and ilerleme > 0:
                self.etiket_yerleri[durak["ad"]] = etiket_yeri(capa)
            kare = etiket_ok(kare, capa, durak, ilerleme, self.etiket_yerleri.get(durak["ad"], etiket_yeri(capa)))

        if TUR_BIT + KART_S + 0.2 <= tv < CALISMA_BIT:             # canlı etiketler (bölüm kartından sonra)
            a = yumusak((tv - TUR_BIT - KART_S - 0.2) / 0.5) * yumusak((CALISMA_BIT - tv) / 0.4)
            if a > 0.05:
                for n, ad in enumerate(ISTASYONLAR):
                    r = k.kare(t, n)
                    c = izdusum(s.buyuk, [s.kamera_konumu(ad)], W, H)
                    mod = "TAKİP" if (r is not None and r[13] == 1) else "ARAMA"
                    uzk = math.dist((*ISTASYONLAR[ad], ZG), p)
                    kare = isaret_etiketi(kare, None if c is None else c[0], f"{ad} · {mod} · {uzk:.2f} m",
                                          (80, 220, 110))
                o = k.olcum(t)
                c = izdusum(s.buyuk, [p], W, H)
                if o is not None:
                    e = 1000 * np.linalg.norm(o[1] - o[0])
                    kare = isaret_etiketi(kare, None if c is None else c[0],
                                          f"hedef · {np.linalg.norm(o[1] - self.orta):.2f} m · hata {e:.0f} mm",
                                          (255, 200, 60))

        if EKRAN_GIRIS - 0.8 < tv < EKRAN_BIT + 0.8:               # ekran kaydı
            if arayuz is None:
                arayuz = self.ui.ciz(t, [s.kamera_gozu(a) for a in ISTASYONLAR])
            tam = Image.new("RGB", (W, H), (8, 10, 14)); tam.paste(arayuz, ((W - UW) // 2, 0))
            a = yumusak(min((tv - (EKRAN_GIRIS - 0.8)) / 0.8, (EKRAN_BIT + 0.8 - tv) / 0.8))
            kare = (kare * (1 - a) + np.asarray(tam) * a).astype(np.uint8)

        basla = {"tur": BASLIK_BIT, "calisma": TUR_BIT, "ekran": CALISMA_BIT}
        for ad, no, bas, alt in BOLUMLER:
            t0 = basla[ad]
            if t0 <= tv < t0 + KART_S:
                a = min(yumusak((tv - t0) / 0.4), yumusak((t0 + KART_S - tv) / 0.4))
                kare = bolum_karti(kare, a, no, bas, alt)
        if tv < BASLIK_BIT:
            a = yumusak((BASLIK_BIT - tv) / 0.6) if tv > BASLIK_BIT - 0.6 else yumusak(tv / 0.5)
            kare = baslik_karti(kare, a, [("Byetrio", 34, True, (60, 200, 255)),
                                          ("BEY-STAR", 104, True, (255, 255, 255)),
                                          ("Silent Tracking And Ranging", 40, False, (220, 225, 235)),
                                          ("İki kameralı pasif drone tespit, takip ve konumlandırma sistemi", 30, False,
                                           (190, 198, 212))])
        if tv >= CIKIS_BIT - 1.0:
            a = yumusak((tv - (CIKIS_BIT - 1.0)) / 1.2)
            kare = baslik_karti(kare, a, [("BEY-STAR", 84, True, (255, 255, 255)),
                                          ("Byetrio · Efe Evran Ferek · İlker Yasin İsmailoğlu · Berkay Dal", 32, False,
                                           (220, 225, 235)),
                                          ("Danışman: Doç. Dr. Muhammet Garip", 28, False, (190, 198, 212)),
                                          ("YTÜ Mekatronik Mühendisliği · MKT4111 · Yıldız Kaşifleri 2027", 28, False,
                                           (60, 200, 255))])
        if not (EKRAN_GIRIS - 0.4 < tv < EKRAN_BIT + 0.4) and tv < CIKIS_BIT - 1.0:
            kare = filigran(kare)
        return kare


def main(deneme=False):
    v = Video()
    if deneme:
        for tv in [2.0] + [GIRIS + DURAK_S * (i + 0.6) for i in range(len(DURAKLAR))] + \
                  [TUR_BIT + 5.0, EKRAN_GIRIS + 6.0, SON - 2.0]:
            Image.fromarray(v.kare(tv)).save(KAYIT / f"tanitim_deneme_{tv:05.1f}.png")
            print("deneme", round(tv, 1), flush=True)
        return
    ad = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--cikti=")), "tanitim.mp4")
    yaz = imageio.get_writer(KAYIT / ad, fps=FPS, codec="libx264", quality=8, macro_block_size=8)
    n = int(SON * FPS)
    for i in range(n):
        yaz.append_data(v.kare(i / FPS))
        if i % 150 == 0:
            print(f"{i / FPS:5.1f} / {SON:.0f} s", flush=True)
    yaz.close()
    print("kaydedildi:", KAYIT / ad)


if __name__ == "__main__":
    main(deneme="--deneme" in sys.argv)
