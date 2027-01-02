"""Gimbal takibi: step motor + TMC2209 + AS5600 + NUCLEO kontrolü + kamera/tespit + dizüstü döngüsü.

Zincir (her istasyon, iki eksen):
  kamera (60 Hz donanım tetiği, iki kamera aynı anda) → MuJoCo görüntüsü → koyu leke tespiti (OpenCV)
  → ~12 ms sonra dizüstünde: piksel + tetik anındaki enkoder açısı → hedefin mutlak pan/tilt açısı
  → alfa-beta süzgeci (açı + açısal hız) → gecikme kadar ileri kestirim → seri port (1 ms) → NUCLEO
  → 1 kHz: enkoderle kapalı çevrim hız komutu (hız ve ivme sınırlı) → STEP darbeleri (1/16, sürücüde 1/256)
  → TMC2209 akım kontrolü (12 V sınırlı, zıt EMK'li) → iki fazlı hibrit step motor torku (+ detent)
  → GT2 1:3 → eksen (MuJoCo: atalet, sürtünme, yer çekimi).
Hedef görüş alanında değilse dizüstü tarama yapar (arama), bulunca takibe geçer, kaybedince aramaya döner.

Drone, drone_ucus.py'nin kaydettiği gerçek yörüngeden tekrar oynatılır (kayitlar/drone_<senaryo>.csv).

Çıktılar (kayitlar/):  takip_<senaryo>.npz   bütün kayıtlar (1 kHz motor/enkoder, 60 Hz kare kayıtları)
                       takip_<senaryo>.png   grafikler
                       takip_<senaryo>.mp4   iki kameranın gözü, artı = görüntü merkezi, daire = tespit (--video)

Çalıştırma:  python gimbal_takip.py sekiz rastgele --video
"""
import argparse
import heapq
import math
from pathlib import Path

import cv2
import mujoco
import numpy as np

from istasyon import SEHPA_H, TILT_YUKSEKLIK
from parcalar import D20, D60, EKSEN_MESAFESI, ENKODER, KAMERA, KAYIS, MOTOR, ORAN, SURUCU
from sinif import ISTASYONLAR, kur, nisan

KLASOR = Path(__file__).parent
GUNCEL_GOVDE = __import__("os").environ.get("BEYSTAR_GOVDE") == "guncel"    # bkz. govde.py
KAYIT = KLASOR / "kayitlar" / ("guncel_govde" if GUNCEL_GOVDE else "")
KAYIT.mkdir(parents=True, exist_ok=True)
DT = 0.0001                  # fizik adımı (s): rotor–kayış modu ~600 Hz, onu rahat çözer
KONTROL_DT = 0.001           # NUCLEO döngüsü
W_PX, H_PX = 1280, 800
CX, CY = (W_PX - 1) / 2, (H_PX - 1) / 2
F_PX = KAMERA["odak_px"]
ZT = (SEHPA_H + TILT_YUKSEKLIK) / 1000
EKSENLER = [(ad, ek) for ad in ISTASYONLAR for ek in ("pan", "tilt")]   # 4 eksen, sıra sabit

# NUCLEO kontrol parametreleri (önerimiz)
# Hızlı döngü motora verilen ADIM konumunu izler (içinde rezonans yok); enkoder yalnızca yavaş bir
# düzeltme (adım konumu − gerçek açı farkı, 0,2 s süzgeç) olarak girer. Enkoderi doğrudan hızlı döngüye
# koymak pan ekseninin ~32 Hz rezonansını büyütüp adım kaçırtıyor (ilk denemede görüldü).
KP = 40.0                    # 1/s — adım konumu hatasından hız düzeltmesi
TAU_DUZELTME = 0.2           # s — enkoder düzeltmesinin süzgeci
W_MAX = math.radians(150)    # eksen hız sınırı
A_MAX = math.radians(1500)   # eksen ivme sınırı
# dizüstü
ALFA, BETA = 0.55, 0.20      # alfa-beta süzgeci
KAYIP_S = 0.25               # bu kadar süre görülmezse aramaya dön
ARAMA_HIZ = math.radians(40)
ARAMA_PAN = math.radians(55)
ARAMA_TILT = [0.0, math.radians(-14)]   # iki sıra: ufuk ve 14° yukarı
ESIK = 60                    # koyu leke eşiği (gri düzey)


# ---------------------------------------------------------------- step motor + TMC2209
class StepMotorlar:
    """N motor birden. th_cmd: sürücünün hedeflediği mil açısı (rad); akım kontrolü 12 V ile sınırlı."""

    def __init__(self, n):
        self.n = n
        self.th_cmd = np.zeros(n)
        self.I = SURUCU["akim_tepe"]
        self.ia = np.full(n, self.I); self.ib = np.zeros(n)
        self.q = 2 * math.pi / (200 * SURUCU["interpolasyon"])
        self.Vmax = SURUCU["besleme"] - SURUCU["dusum"]
        a = MOTOR["R"] * DT / MOTOR["L"]
        self.ex = math.exp(-a)
        self.doyum = np.zeros(n, bool)

    def tork(self, th, w):
        R, kt, Np = MOTOR["R"], MOTOR["kt"], MOTOR["kutup_cifti"]
        the_cmd = Np * np.round(self.th_cmd / self.q) * self.q
        the = Np * th
        hedef = (self.I * np.cos(the_cmd), self.I * np.sin(the_cmd))
        emk = (-kt * w * np.sin(the), kt * w * np.cos(the))
        self.doyum[:] = False
        yeni = []
        for i, i_h, e in ((self.ia, hedef[0], emk[0]), (self.ib, hedef[1], emk[1])):
            # tek adımda hedef akıma ulaştıracak gerilim (deadbeat), besleme ile sınırlı
            v = R * (i_h - i * self.ex) / (1 - self.ex) + e
            self.doyum |= np.abs(v) > self.Vmax
            v = np.clip(v, -self.Vmax, self.Vmax)
            yeni.append(i * self.ex + (v - e) / R * (1 - self.ex))
        self.ia, self.ib = yeni
        return kt * (-self.ia * np.sin(the) + self.ib * np.cos(the)) - MOTOR["detent"] * np.sin(4 * the)

    def elektrik_gecikme(self, th):
        """Komut ile gerçek rotor arasındaki elektrik açısı farkı (°); 90°'de tork tepe, >180° adım kaçırma."""
        Np = MOTOR["kutup_cifti"]
        return np.degrees(Np * (np.round(self.th_cmd / self.q) * self.q - th))


# ---------------------------------------------------------------- GT2 kayış
class Kayislar:
    """Her eksende iki kol: F = T0 + k·uzama (+ sönüm), sıfırın altına inemez. Motor 20 diş, eksen 60 diş."""

    def __init__(self, n):
        r1, r2 = D20 / 2000, D60 / 2000
        self.r1, self.r2 = r1, r2
        L = math.sqrt((EKSEN_MESAFESI / 1000) ** 2 - (r2 - r1) ** 2)   # düz kol boyu
        self.k = KAYIS["EA"] / L
        self.c = KAYIS["kayip"] * self.k / (2 * math.pi * 50)
        self.T0 = KAYIS["on_gerginlik"]
        self.gevsek = np.zeros(n, bool)

    def tork(self, th_m, w_m, th_e, w_e):
        """Döner: (motor rotoruna tork, eksene tork, uzama). Motor öndeyse gergin kol uzar."""
        uzama = self.r1 * th_m - self.r2 * th_e
        hiz = self.r1 * w_m - self.r2 * w_e
        dF = self.k * uzama + self.c * hiz
        F1 = np.maximum(0.0, self.T0 + dF)
        F2 = np.maximum(0.0, self.T0 - dF)
        self.gevsek = (F1 == 0) | (F2 == 0)
        fark = F1 - F2
        return -self.r1 * fark, self.r2 * fark, uzama


# ---------------------------------------------------------------- AS5600 + LUT
class Enkoderler:
    def __init__(self, n, rng):
        self.rng = rng
        self.faz = rng.uniform(0, 2 * math.pi, (n, 2))
        A1, A2 = ENKODER["harmonik_derece"]
        self.A = np.radians([A1, A2]) * ENKODER["lut_kalan"]
        self.adim = 2 * math.pi / 2 ** ENKODER["bit"]
        self.sigma = math.radians(ENKODER["gurultu_derece"])

    def oku(self, q):
        hata = self.A[0] * np.sin(q + self.faz[:, 0]) + self.A[1] * np.sin(2 * q + self.faz[:, 1])
        ham = q + hata + self.sigma * self.rng.standard_normal(q.shape)
        return np.round(ham / self.adim) * self.adim


# ---------------------------------------------------------------- kamera geometrisi ve tespit
C0 = np.column_stack([(0, -1, 0), (0, 0, 1), (-1, 0, 0)])  # kamera eksenleri tilt gövdesinde


def kamera_R(pan, tilt):
    cp, sp, ct, st = math.cos(pan), math.sin(pan), math.cos(tilt), math.sin(tilt)
    Rz = np.array([[cp, -sp, 0], [sp, cp, 0], [0, 0, 1]])
    Ry = np.array([[ct, 0, st], [0, 1, 0], [-st, 0, ct]])
    return Rz @ Ry @ C0


def pikselden_aci(u, v, pan_enc, tilt_enc):
    """Tespit edilen piksel + enkoder açıları → hedefin istasyona göre pan/tilt açısı."""
    d = kamera_R(pan_enc, tilt_enc) @ np.array([(u - CX) / F_PX, -(v - CY) / F_PX, -1.0])
    return math.atan2(d[1], d[0]), -math.atan2(d[2], math.hypot(d[0], d[1]))


GENISLET = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
KAPAT = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
ARKA_ORAN = 0.75             # ince tespit: yerel arka planın %75'inden daha koyu pikseller (pervaneler dışarıda)
ALT_KARE = 3                 # pozlama boyunca alınan alt görüntü sayısı (0, 1, 2 ms)
ALT_DT = KAMERA["pozlama_ms"] / 1000 / (ALT_KARE - 1)


def sensor_ve_mjpg(isik, rng):
    """Işık (0–255, float) → foton gürültüsü + okuma gürültüsü → 8 bit → MJPG sıkıştırma/çözme."""
    e = KAMERA["tam_kuyu_e"] / 255.0
    isik = np.clip(isik, 0, 255)
    # foton gürültüsü (Poisson, bu sayılarda Gauss'a çok yakın) + okuma gürültüsü
    sigma = np.sqrt(isik / e + KAMERA["okuma_gurultusu_dn"] ** 2)
    dn = isik + sigma * rng.standard_normal(isik.shape, dtype=np.float32)
    gri = np.clip(np.round(dn), 0, 255).astype(np.uint8)
    _, jpg = cv2.imencode(".jpg", gri, [cv2.IMWRITE_JPEG_QUALITY, KAMERA["jpeg_kalite"]])
    return cv2.imdecode(jpg, cv2.IMREAD_GRAYSCALE)


def tespit(gri):
    """Aydınlık arka planda koyu drone → (u, v, alan, kenara_degiyor) ya da None.

    1) Kaba: sabit eşik, maske genişletilerek parçalar (ince kollar, pervaneler) tek leke yapılır.
    2) İnce: lekenin çevresinde yerel arka plan (morfolojik kapama, 1/4 ölçek) çıkarılır; arka planın
       %75'inden koyu pikseller alınır. Böylece yarı saydam pervaneler, koyu duvar önünde bile, ağırlık
       merkezini kaydırmaz (sabit eşikte RMS 3,0 px → 1,4 px, rastgele 400 görünüşte).
    """
    _, ikili = cv2.threshold(gri, ESIK, 255, cv2.THRESH_BINARY_INV)
    n, etiket, ist, _ = cv2.connectedComponentsWithStats(cv2.dilate(ikili, GENISLET), connectivity=8)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(ist[1:, cv2.CC_STAT_AREA]))
    ys, xs = np.nonzero((etiket == i) & (ikili > 0))
    if len(xs) < 15:
        return None
    x0, y0, w, h = ist[i, :4]
    kenar = x0 <= 0 or y0 <= 0 or x0 + w >= gri.shape[1] or y0 + h >= gri.shape[0]
    u, v = float(xs.mean()), float(ys.mean())
    # ince tespit
    R = int(max(w, h) * 0.75) + 40
    a0, b0 = max(0, int(u) - R), max(0, int(v) - R)
    roi = gri[b0:int(v) + R, a0:int(u) + R]
    kucuk = cv2.resize(roi, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    arka = cv2.resize(cv2.morphologyEx(kucuk, cv2.MORPH_CLOSE, KAPAT), (roi.shape[1], roi.shape[0]),
                      interpolation=cv2.INTER_LINEAR).astype(float)
    ince = ((arka - roi) > ARKA_ORAN * arka).astype(np.uint8)
    n2, et2, ist2, _ = cv2.connectedComponentsWithStats(cv2.dilate(ince, GENISLET), connectivity=8)
    if n2 > 1:
        j = 1 + int(np.argmax(ist2[1:, cv2.CC_STAT_AREA]))
        ys2, xs2 = np.nonzero((et2 == j) & (ince > 0))
        if len(xs2) >= 10:
            u, v = float(xs2.mean()) + a0, float(ys2.mean()) + b0
    return u, v, len(xs), kenar


# ---------------------------------------------------------------- dizüstü (her istasyon)
class Dizustu:
    def __init__(self, ad):
        self.ad = ad
        self.mod = "arama"
        self.x = np.zeros(2); self.v = np.zeros(2)
        self.t_son = None; self.t_gordu = -1e9
        self.ilk_kilit = None
        self.arama_t0 = 0.0; self.arama_pan0 = 0.0; self.arama_yon = 1.0 if ISTASYONLAR[ad][1] < 0 else -1.0

    def isle(self, t_simdi, t_tetik, tespit_, enc):
        """Bir kare sonucu → NUCLEO'ya (açı, hız) komutu (pan ve tilt)."""
        if tespit_ is not None:
            olcum = np.array(pikselden_aci(tespit_[0], tespit_[1], enc[0], enc[1]))
            if self.mod != "takip":
                self.mod = "takip"; self.x = olcum; self.v[:] = 0; self.t_son = t_tetik
                if self.ilk_kilit is None:
                    self.ilk_kilit = t_tetik
            else:
                dt = t_tetik - self.t_son
                tahmin = self.x + self.v * dt
                r = olcum - tahmin
                self.x = tahmin + ALFA * r
                self.v = self.v + BETA * r / dt
                self.t_son = t_tetik
            self.t_gordu = t_tetik
        elif self.mod == "takip" and t_tetik - self.t_gordu > KAYIP_S:
            self.mod = "arama"; self.arama_t0 = t_simdi; self.arama_pan0 = self.x[0]
        if self.mod == "takip":
            ileri = t_simdi + KAMERA["seri_ms"] / 1000 - self.t_son
            return self.x + self.v * ileri, self.v.copy()
        return self._tarama(t_simdi)

    def _tarama(self, t):
        """Üçgen dalga pan taraması ±55°, her geçişte tilt sırası değişir."""
        s = (t - self.arama_t0) * ARAMA_HIZ
        L = 2 * ARAMA_PAN
        faz = (self.arama_yon * s + self.arama_pan0 + ARAMA_PAN) % (2 * L)
        if faz < L:
            pan, w = -ARAMA_PAN + faz, ARAMA_HIZ * self.arama_yon
        else:
            pan, w = ARAMA_PAN - (faz - L), -ARAMA_HIZ * self.arama_yon
        sira = int((self.arama_yon * s + self.arama_pan0 + ARAMA_PAN) // L) % len(ARAMA_TILT)
        return np.array([pan, ARAMA_TILT[sira]]), np.array([w, 0.0])


# ---------------------------------------------------------------- drone yörüngesini tekrar oynatma
class DroneOynatici:
    def __init__(self, senaryo):
        d = np.loadtxt(KLASOR / "kayitlar" / f"drone_{senaryo}.csv", delimiter=",", skiprows=1)
        self.t = d[:, 0]; self.p = d[:, 1:4]; self.q = d[:, 7:11]
        self.sure = self.t[-1]

    def __call__(self, t):
        p = np.array([np.interp(t, self.t, self.p[:, i]) for i in range(3)])
        q = np.array([np.interp(t, self.t, self.q[:, i]) for i in range(4)])
        return p, q / np.linalg.norm(q)


# ---------------------------------------------------------------- simülasyon
def calistir(senaryo, video=False, tohum=3):
    kur()
    model = mujoco.MjModel.from_xml_path(str(KLASOR / "sahne.xml"))
    if GUNCEL_GOVDE:
        import govde
        govde.uygula(model)
    model.opt.timestep = DT
    # Görsel pervane kanatları (videolar için, 30 Ekim) burada dönmez ve tespitin bulduğu merkezi ~3 px yukarı
    # çeker; kameranın gördüğü görüntüde gizlenir.
    for g in range(model.ngeom):
        if "kanat" in model.geom(g).name:
            model.geom_rgba[g, 3] = 0
    data = mujoco.MjData(model)
    rng = np.random.default_rng(tohum)
    drone = DroneOynatici(senaryo)
    jq = model.jnt_qposadr[model.joint("drone").id]
    jv = model.jnt_dofadr[model.joint("drone").id]
    qadr = np.array([model.jnt_qposadr[model.joint(f"{a}_{e}").id] for a, e in EKSENLER])
    vadr = np.array([model.jnt_dofadr[model.joint(f"{a}_{e}").id] for a, e in EKSENLER])
    akt = np.array([model.actuator(f"{a}_{e}_tork").id for a, e in EKSENLER])
    rq = np.array([model.jnt_qposadr[model.joint(f"{a}_{e}_rotor").id] for a, e in EKSENLER])
    rv = np.array([model.jnt_dofadr[model.joint(f"{a}_{e}_rotor").id] for a, e in EKSENLER])
    kayis = Kayislar(4)
    motor = StepMotorlar(4)
    enk = Enkoderler(4, rng)
    diz = {ad: Dizustu(ad) for ad in ISTASYONLAR}

    # NUCLEO durumu: son komut (açı, hız, geçerlilik zamanı) ve çıkış hızı
    kom_x = np.zeros(4); kom_v = np.zeros(4); kom_t = np.zeros(4)
    w_cikis = np.zeros(4)
    duzeltme = np.zeros(4)   # adım konumu − enkoder (mikroadım hatası, yer çekimi sarkması, ...)
    uzama = np.zeros(4)
    bekleyen = []        # (varış zamanı, sıra, tür, yük) — dizüstü ve NUCLEO arasındaki gecikmeli mesajlar
    sira = 0

    rend = mujoco.Renderer(model, H_PX, W_PX)
    yaz = None
    if video:
        import imageio.v2 as imageio
        yaz = imageio.get_writer(KAYIT / f"takip_{senaryo}.mp4", fps=30, codec="libx264", quality=7,
                                 macro_block_size=8)

    T_tetik = 1 / KAMERA["tetik_hz"]
    sonraki_tetik = 0.0
    poz = None           # süren pozlama
    kare_no = 0
    n_adim = int(drone.sure / DT)
    adim_kontrol = round(KONTROL_DT / DT)
    log_hizli = []       # 1 kHz
    log_kare = []        # her kare, her istasyon

    for k in range(n_adim):
        t = k * DT
        p, q = drone(t)
        data.qpos[jq:jq + 3] = p; data.qpos[jq + 3:jq + 7] = q; data.qvel[jv:jv + 6] = 0
        qg = data.qpos[qadr].copy(); wg = data.qvel[vadr].copy()
        qr = data.qpos[rq].copy(); wr = data.qvel[rv].copy()      # motor rotorları (mil açısı)

        # --- kamera: tetikle iki kamera aynı anda pozlanır. Pozlama boyunca ALT_KARE görüntü alınıp
        # ortalanır (hareket bulanıklığı); enkoderler pozlamanın ortasında kilitlenir.
        if poz is None and t >= sonraki_tetik - 1e-12:
            poz = dict(t0=t, i=0, top=[np.zeros((H_PX, W_PX), np.float32) for _ in ISTASYONLAR])
            sonraki_tetik += T_tetik
        if poz is not None and t >= poz["t0"] + poz["i"] * ALT_DT - 1e-12:
            mujoco.mj_forward(model, data)
            for n, ad in enumerate(ISTASYONLAR):
                rend.update_scene(data, f"{ad}_kamera")
                poz["top"][n] += cv2.cvtColor(rend.render(), cv2.COLOR_RGB2GRAY)
            if poz["i"] == ALT_KARE // 2:
                poz["enc"] = enk.oku(qg); poz["q"] = qg.copy(); poz["p"] = p.copy()
            poz["i"] += 1
            if poz["i"] == ALT_KARE:
                t_orta = poz["t0"] + KAMERA["pozlama_ms"] / 2000
                enc_kilit = poz["enc"]
                goz = []
                for n, ad in enumerate(ISTASYONLAR):
                    gri = sensor_ve_mjpg(poz["top"][n] / ALT_KARE, rng)
                    bul = tespit(gri)
                    gec = (KAMERA["gecikme_ms"][0] + rng.uniform(-1, 1) * KAMERA["gecikme_ms"][1]) / 1000
                    heapq.heappush(bekleyen, (t + gec, sira, "kare",
                                              (ad, t_orta, bul, enc_kilit[2 * n:2 * n + 2].copy())))
                    sira += 1
                    # gerçek (pozlama ortası): drone konumu ve onu ortalamak için gereken açılar
                    ideal = np.radians(nisan(ISTASYONLAR[ad], poz["p"]))
                    log_kare.append([t_orta, n, *(bul[:2] if bul else (np.nan, np.nan)), *enc_kilit[2 * n:2 * n + 2],
                                     *poz["q"][2 * n:2 * n + 2], *ideal, *poz["p"], 0.0,
                                     float(bul[3]) if bul else np.nan])
                    if yaz is not None and kare_no % 2 == 0:
                        goz.append(_isaretle(gri, bul, diz[ad].mod, ad))
                if goz:
                    yaz.append_data(np.hstack(goz))
                kare_no += 1
                poz = None

        # --- gecikmeli mesajlar: kare sonuçları dizüstüne, komutlar NUCLEO'ya
        while bekleyen and bekleyen[0][0] <= t:
            t_var, _, tur, yuk = heapq.heappop(bekleyen)
            if tur == "kare":
                ad, t_tet, bul, enc2 = yuk
                x, v = diz[ad].isle(t_var, t_tet, bul, enc2)
                # mod bilgisi kare kaydına
                for satir in reversed(log_kare):
                    if satir[0] == t_tet and satir[1] == list(ISTASYONLAR).index(ad):
                        satir[13] = 1.0 if diz[ad].mod == "takip" else 0.0
                        break
                heapq.heappush(bekleyen, (t_var + KAMERA["seri_ms"] / 1000, sira, "komut", (ad, x, v)))
                sira += 1
            else:
                ad, x, v = yuk
                n = list(ISTASYONLAR).index(ad)
                kom_x[2 * n:2 * n + 2] = x; kom_v[2 * n:2 * n + 2] = v; kom_t[2 * n:2 * n + 2] = t_var

        # --- NUCLEO 1 kHz: enkoder → hız komutu → STEP
        if k % adim_kontrol == 0:
            enc = enk.oku(qg)
            adim_konum = motor.th_cmd / ORAN
            duzeltme += (adim_konum - enc - duzeltme) * KONTROL_DT / TAU_DUZELTME
            hedef = kom_x + kom_v * (t - kom_t)
            hata = (hedef + duzeltme - adim_konum + math.pi) % (2 * math.pi) - math.pi
            w_ist = np.clip(kom_v + KP * hata, -W_MAX, W_MAX)
            w_cikis = w_cikis + np.clip(w_ist - w_cikis, -A_MAX * KONTROL_DT, A_MAX * KONTROL_DT)
            lag = motor.elektrik_gecikme(qr)
            log_hizli.append([t, *qg, *enc, *hedef, *w_cikis, *lag, *data.ctrl[akt], *motor.doyum,
                              *(qr / ORAN - qg), *uzama, *kayis.gevsek])
        motor.th_cmd += ORAN * w_cikis * DT

        # --- motor torku → rotor; kayış rotor ile ekseni bağlar
        data.ctrl[akt] = motor.tork(qr, wr)
        t_rotor, t_eksen, uzama = kayis.tork(qr, wr, qg, wg)
        data.qfrc_applied[rv] = t_rotor
        data.qfrc_applied[vadr] = t_eksen
        mujoco.mj_step(model, data)

    rend.close()
    if yaz is not None:
        yaz.close()
    sonuc = dict(hizli=np.array(log_hizli), kare=np.array(log_kare),
                 ilk_kilit=np.array([diz[a].ilk_kilit if diz[a].ilk_kilit is not None else np.nan for a in ISTASYONLAR]))
    np.savez_compressed(KAYIT / f"takip_{senaryo}.npz", **sonuc)
    return sonuc


def _isaretle(gri, bul, mod, ad):
    k = cv2.cvtColor(cv2.resize(gri, (640, 400), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2RGB)
    cv2.drawMarker(k, (320, 200), (0, 200, 0), cv2.MARKER_CROSS, 24, 1)
    if bul:
        cv2.circle(k, (int(bul[0] / 2), int(bul[1] / 2)), 14, (230, 40, 40), 2)
    renk = (0, 150, 0) if mod == "takip" else (200, 120, 0)
    cv2.putText(k, f"{ad}  {mod.upper()}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, renk, 2)
    return k


# ---------------------------------------------------------------- özet ve grafik
def ozet(s):
    h, kr = s["hizli"], s["kare"]
    print(f"  ilk kilitlenme: " + ", ".join(f"{a} {t:.2f} s" for a, t in zip(ISTASYONLAR, s["ilk_kilit"])))
    for n, ad in enumerate(ISTASYONLAR):
        r = kr[kr[:, 1] == n]
        takip = r[:, 13] == 1
        # kilitten 1 s sonrası: ilk yakalamadaki büyük geçiş ayrı tutulur
        sonra = r[:, 0] >= s["ilk_kilit"][n] + 1.0 if takip.any() else np.zeros(len(r), bool)
        gorulen = ~np.isnan(r[:, 2])
        du, dv = r[:, 2] - CX, r[:, 3] - CY
        m = sonra & gorulen
        ideal, gercek = r[:, 8:10], r[:, 6:8]
        isaret = np.degrees(np.hypot(*(gercek - ideal).T))
        print(f"  {ad} (kilit+1 s sonrası): görülen kare %{100 * gorulen[sonra].mean():.1f} | "
              f"merkezden sapma RMS {np.sqrt(np.mean(du[m]**2 + dv[m]**2)):.1f} px, en çok "
              f"{np.nanmax(np.hypot(du[m], dv[m])):.0f} px (görüş sınırı ±640/±400) | "
              f"nişan hatası RMS {np.sqrt(np.mean(isaret[sonra]**2)):.3f}°")
    q, enc = h[:, 1:5], h[:, 5:9]
    eh = np.degrees((enc - q + math.pi) % (2 * math.pi) - math.pi)
    lag = h[:, 17:21]; tork = h[:, 21:25]
    print(f"  enkoder hatası RMS {np.sqrt(np.mean(eh**2)):.4f}° (bir piksel ≈ {math.degrees(1 / F_PX):.4f}°)")
    print(f"  motor: komut–rotor farkı en çok {np.abs(lag).max():.1f}° elektrik (90° tork tepesi, 180° adım kaçırma) | "
          f"mil torku en çok {np.abs(tork).max() * 1000:.1f} mN·m / {MOTOR['kt'] * SURUCU['akim_tepe'] * 1000:.0f} | "
          f"gerilim doyumu %{100 * h[:, 25:29].mean():.2f}")
    sapma = np.degrees(h[:, 29:33])
    print(f"  kayış: motor/3 − eksen açısı RMS pan {np.sqrt(np.mean(sapma[:, [0, 2]]**2)):.4f}°, "
          f"tilt {np.sqrt(np.mean(sapma[:, [1, 3]]**2)):.4f}°, en çok {np.abs(sapma).max():.3f}° "
          f"(enkoder motor milinde olsaydı bu kadar hata eklenirdi) | kol boşalması %{100 * h[:, 37:41].mean():.2f}")
    w = h[:, 13:17]
    print(f"  eksen hızı en çok pan {np.degrees(np.abs(w[:, [0, 2]]).max()):.0f}°/s, "
          f"tilt {np.degrees(np.abs(w[:, [1, 3]]).max()):.0f}°/s")


def grafik(senaryo, s):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    h, kr = s["hizli"], s["kare"]
    fig, ax = plt.subplots(4, 2, figsize=(14, 11), sharex=True)
    for n, ad in enumerate(ISTASYONLAR):
        r = kr[kr[:, 1] == n]
        for j, ek in enumerate(("pan", "tilt")):
            a = ax[0, n]
            a.plot(r[:, 0], np.degrees(r[:, 8 + j]), "--", lw=1, color=f"C{j}", alpha=0.6, label=f"{ek} gereken")
            a.plot(r[:, 0], np.degrees(r[:, 6 + j]), lw=1, color=f"C{j}", label=f"{ek} gerçek")
        ax[0, n].set_title(f"{ad}: eksen açıları (°)"); ax[0, n].legend(fontsize=7, ncol=2)
        ax[1, n].plot(r[:, 0], r[:, 2] - CX, ".", ms=1.5, label="u − merkez")
        ax[1, n].plot(r[:, 0], r[:, 3] - CY, ".", ms=1.5, label="v − merkez")
        ax[1, n].axhspan(-400, 400, color="0.92", zorder=-1)
        ax[1, n].set_ylim(-660, 660); ax[1, n].set_title("drone'un görüntü merkezinden sapması (px)")
        ax[1, n].legend(fontsize=7, markerscale=6)
        ax[2, n].plot(h[:, 0], h[:, 17 + 2 * n], lw=0.6, label="pan")
        ax[2, n].plot(h[:, 0], h[:, 18 + 2 * n], lw=0.6, label="tilt")
        ax[2, n].axhline(90, color="C3", ls="--", lw=0.7); ax[2, n].axhline(-90, color="C3", ls="--", lw=0.7)
        ax[2, n].set_title("motor: komut–rotor elektrik açısı farkı (°)"); ax[2, n].legend(fontsize=7)
        eh = np.degrees((h[:, 5 + 2 * n:7 + 2 * n] - h[:, 1 + 2 * n:3 + 2 * n] + math.pi) % (2 * math.pi) - math.pi)
        ax[3, n].plot(h[:, 0], eh[:, 0], lw=0.4, label="pan"); ax[3, n].plot(h[:, 0], eh[:, 1], lw=0.4, label="tilt")
        ax[3, n].set_title("enkoder hatası (°)"); ax[3, n].set_xlabel("zaman (s)"); ax[3, n].legend(fontsize=7)
    for a in ax.flat:
        a.grid(alpha=0.3)
    fig.suptitle(f"Gimbal takibi — {senaryo}")
    fig.tight_layout()
    fig.savefig(KAYIT / f"takip_{senaryo}.png", dpi=105)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("senaryo", nargs="*", default=["sekiz", "rastgele"])
    ap.add_argument("--video", action="store_true")
    a = ap.parse_args()
    for s in a.senaryo:
        print(f"[{s}]")
        sonuc = calistir(s, video=a.video)
        ozet(sonuc); grafik(s, sonuc)
