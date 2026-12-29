"""Drone uçuşu: dört pervanenin itkisiyle fiziksel uçuş + uçuş kontrolcüsü + iki yörünge senaryosu.

Senaryolar:  sekiz     — yatay düzlemde sekiz çizer (ileri–geri ±1,2 m, yanal ±2 m), tepe hızı ~2,5 m/s
             rastgele  — rastgele frekanslı sinüslerin toplamı: yavaş sürüklenme + ani yön değişimleri

Kontrolcü: geometrik SO(3) kontrolcüsü (Lee, Leok, McClamroch 2010) — konum hatasından istenen itki
vektörü, oradan istenen yönelim, yönelim hatasından gövde torku; karıştırıcı (mixer) bunu dört pervane
itkisine böler. Gerçek uçuş kartı gibi 500 Hz'de çalışır; pervanelerde 25 ms gecikme ve %1,5 itki gürültüsü var.

Çıktılar (kayitlar/):  drone_<senaryo>.csv  (100 Hz gerçek konum = ileride ölçümle karşılaştırılacak "doğru")
                       drone_<senaryo>.png  (üstten yörünge + zaman grafikleri)
                       drone_<senaryo>.mp4  (genel görünüm + iki istasyon kamerasının gözü; --video ile)

Çalıştırma:  python drone_ucus.py sekiz --video
"""
import argparse
import csv
import math
from pathlib import Path

import mujoco
import numpy as np

from sinif import DRONE_BASLANGIC, ISTASYONLAR, PERVANE, SINIF, kur, nisan

KLASOR = Path(__file__).parent
KAYIT = KLASOR / "kayitlar"
KAYIT.mkdir(exist_ok=True)
G = 9.81
RHO, CDA = 1.2, 0.012          # hava yoğunluğu, sürükleme alanı (m², tahmin)
KONTROL_HZ = 500
KAYIT_HZ = 100
MERKEZ = np.array(DRONE_BASLANGIC)


# ---------------------------------------------------------------- yörüngeler
def _yumusak_baslangic(t, T0=3.0):
    """0'dan 1'e beşinci derece geçiş ve iki türevi (drone durgun başlasın)."""
    if t >= T0:
        return 1.0, 0.0, 0.0
    s = t / T0
    return (10 * s**3 - 15 * s**4 + 6 * s**5,
            (30 * s**2 - 60 * s**3 + 30 * s**4) / T0,
            (60 * s - 180 * s**2 + 120 * s**3) / T0**2)


class Sekiz:
    sure = 38.0

    def __init__(self, Ax=1.2, Ay=2.0, Az=0.4, tepe_hiz=2.5, tau=3.0):
        self.A = np.array([Ax, Ay, Az])
        self.w = tepe_hiz / math.hypot(2 * Ax, Ay)  # t=0 anındaki hız en yüksek
        self.tau = tau

    def __call__(self, t):
        w, tau = self.w, self.tau
        e = math.exp(-t / tau)
        ph, ph1, ph2 = w * (t - tau * (1 - e)), w * (1 - e), w * e / tau  # yumuşak hızlanan faz
        Ax, Ay, Az = self.A
        f = np.array([Ax * math.sin(2 * ph), Ay * math.sin(ph), Az * math.sin(ph)])
        f1 = np.array([2 * Ax * math.cos(2 * ph), Ay * math.cos(ph), Az * math.cos(ph)])
        f2 = np.array([-4 * Ax * math.sin(2 * ph), -Ay * math.sin(ph), -Az * math.sin(ph)])
        return MERKEZ + f, f1 * ph1, f2 * ph1**2 + f1 * ph2


class Rastgele:
    sure = 60.0

    def __init__(self, tohum=7, yari=(1.2, 2.0, 0.8), bilesen=4, fmin=0.07, fmax=0.55):
        r = np.random.default_rng(tohum)
        self.f = r.uniform(fmin, fmax, (3, bilesen))
        self.ph = r.uniform(0, 2 * math.pi, (3, bilesen))
        a = 1 / self.f                                    # yavaş bileşen büyük, hızlı bileşen küçük
        self.a = a / a.sum(axis=1, keepdims=True) * np.array(yari)[:, None]

    def __call__(self, t):
        w = 2 * math.pi * self.f
        arg = w * t + self.ph
        d = (self.a * np.sin(arg)).sum(1)   # |d| ≤ yari; başlangıçta zarf merkezden açılır
        d1 = (self.a * w * np.cos(arg)).sum(1)
        d2 = (-self.a * w**2 * np.sin(arg)).sum(1)
        e, e1, e2 = _yumusak_baslangic(t)
        return MERKEZ + e * d, e1 * d + e * d1, e2 * d + 2 * e1 * d1 + e * d2


class UzakYakin:
    """Derinlikte 3,8 m'den 8,2 m'ye gidip gelir (bazın ortasından), yanlara ve yükseklikte salınır."""
    sure = 45.0
    MERKEZ = np.array([-2.0, 0.0, 2.2])

    def __init__(self, A=(2.2, 1.5, 0.5), w=(0.6, 0.35, 0.5)):
        self.A, self.w = np.array(A), np.array(w)

    def __call__(self, t):
        e, e1, e2 = _yumusak_baslangic(t)
        A, w = self.A, self.w
        d, d1, d2 = A * np.sin(w * t), A * w * np.cos(w * t), -A * w**2 * np.sin(w * t)
        # başlangıç DRONE_BASLANGIC'ten (MERKEZ'den 0,8 m geride) yumuşakça bu yörüngeye geçer
        kayma = (self.MERKEZ - MERKEZ)
        return MERKEZ + e * (kayma + d), e1 * (kayma + d) + e * d1, e2 * (kayma + d) + 2 * e1 * d1 + e * d2


# Deney protokolünün 13 noktalı ızgarası, 4–8 m'ye ölçeklenmiş: üç derinlik (bazın ortasından 4,5 / 6,25 / 8 m).
# Ön ve arka düzlemde merkez + 4 köşe, ortada merkez + 2 yan. Sıra, gidiş yolu kısa olsun diye seçildi.
IZGARA = [(-3.5, 0, 2.2), (-3.5, 1.5, 2.8), (-3.5, -1.5, 2.8), (-3.5, -1.5, 1.6), (-3.5, 1.5, 1.6),
          (-1.75, 1.5, 2.2), (-1.75, 0, 2.2), (-1.75, -1.5, 2.2),
          (0, -1.5, 1.6), (0, -1.5, 2.8), (0, 0, 2.2), (0, 1.5, 2.8), (0, 1.5, 1.6)]


class Izgara:
    """13 noktada asılı kalma (her biri 3 s), aralarında 2,5 s'lik en az sarsıntılı (minimum-jerk) geçiş."""
    BEKLE, GECIS = 3.0, 2.5

    def __init__(self):
        self.noktalar = np.array([DRONE_BASLANGIC] + IZGARA)
        self.sure = 1.0 + len(IZGARA) * (self.GECIS + self.BEKLE)

    def pencereler(self):
        """Her ızgara noktasında asılı kalınan zaman aralığı (başlangıç, bitiş)."""
        return [(1.0 + i * (self.GECIS + self.BEKLE) + self.GECIS, 1.0 + (i + 1) * (self.GECIS + self.BEKLE))
                for i in range(len(IZGARA))]

    def __call__(self, t):
        if t < 1.0:
            return self.noktalar[0].copy(), np.zeros(3), np.zeros(3)
        i, r = divmod(t - 1.0, self.GECIS + self.BEKLE)
        i = min(int(i), len(IZGARA) - 1)
        a, b = self.noktalar[i], self.noktalar[i + 1]
        if r >= self.GECIS:
            return b.copy(), np.zeros(3), np.zeros(3)
        s = r / self.GECIS
        h = 10 * s**3 - 15 * s**4 + 6 * s**5
        h1 = (30 * s**2 - 60 * s**3 + 30 * s**4) / self.GECIS
        h2 = (60 * s - 180 * s**2 + 120 * s**3) / self.GECIS**2
        return a + h * (b - a), h1 * (b - a), h2 * (b - a)


SENARYOLAR = {"sekiz": Sekiz, "rastgele": Rastgele, "uzak": UzakYakin, "izgara": Izgara}


# ---------------------------------------------------------------- kontrolcü
def vee(S):
    return np.array([S[2, 1], S[0, 2], S[1, 0]])


class UcusKontrolcusu:
    def __init__(self, model, govde):
        self.m = model.body_subtreemass[govde]
        Ri = np.zeros(9); mujoco.mju_quat2Mat(Ri, model.body_iquat[govde])
        Ri = Ri.reshape(3, 3)
        self.J = Ri @ np.diag(model.body_inertia[govde]) @ Ri.T
        wn, zeta, wa = 3.0, 0.9, 18.0
        self.kp, self.kv = self.m * wn**2, self.m * 2 * zeta * wn
        self.kR, self.kW = self.J * wa**2, self.J * 2 * 0.8 * wa
        self.max_egim = math.radians(35)
        self.max_yaw_tork = 0.3 * 4 * PERVANE["itki_max"] * PERVANE["tork_orani"] / 2
        # karıştırıcı: [F, Mx, My, Mz] = A · f
        konum = [model.site_pos[model.site(f"drone_itki{n}").id] for n in range(4)]
        self.A = np.array([[1, 1, 1, 1],
                           [p[1] for p in konum],
                           [-p[0] for p in konum],
                           [s * PERVANE["tork_orani"] for s in PERVANE["yon"]]])
        self.Ainv = np.linalg.inv(self.A)
        self.yaw = 0.0

    def __call__(self, p, v, R, W, pd, vd, ad):
        F = -self.kp * (p - pd) - self.kv * (v - vd) + self.m * (ad + np.array([0, 0, G]))
        # eğim sınırı: itki vektörü düşeyden en fazla 35°
        yatay = np.hypot(F[0], F[1]); izin = F[2] * math.tan(self.max_egim)
        if yatay > izin > 0:
            F[:2] *= izin / yatay
        if np.hypot(vd[0], vd[1]) > 0.3:                     # burun gidiş yönüne, en çok 90°/s döner
            hedef = math.atan2(vd[1], vd[0])
            fark = (hedef - self.yaw + math.pi) % (2 * math.pi) - math.pi
            adim = math.radians(90) / KONTROL_HZ
            self.yaw += max(-adim, min(adim, fark))
        b3 = F / np.linalg.norm(F)
        b1c = np.array([math.cos(self.yaw), math.sin(self.yaw), 0])
        b2 = np.cross(b3, b1c); b2 /= np.linalg.norm(b2)
        Rd = np.column_stack([np.cross(b2, b3), b2, b3])
        eR = 0.5 * vee(Rd.T @ R - R.T @ Rd)
        M = -self.kR @ eR - self.kW @ W + np.cross(W, self.J @ W)
        # yaw yetkisi küçük (tork/itki oranı); eğim kontrolünü bozmasın diye sınırlanır
        M[2] = np.clip(M[2], -self.max_yaw_tork, self.max_yaw_tork)
        itki = F @ R[:, 2]
        return np.clip(self.Ainv @ np.concatenate([[itki], M]), 0, PERVANE["itki_max"]), Rd


# ---------------------------------------------------------------- simülasyon
def ucur(senaryo, video=False, tohum=1):
    kur()
    model = mujoco.MjModel.from_xml_path(str(KLASOR / "sahne.xml"))
    data = mujoco.MjData(model)
    govde = model.body("drone").id
    jq = model.jnt_qposadr[model.joint("drone").id]
    jv = model.jnt_dofadr[model.joint("drone").id]
    rotor = [model.actuator(f"drone_rotor{n}").id for n in range(4)]
    gimbal = {ad: (model.jnt_qposadr[model.joint(f"{ad}_pan").id], model.jnt_qposadr[model.joint(f"{ad}_tilt").id],
                   model.jnt_dofadr[model.joint(f"{ad}_pan").id], model.jnt_dofadr[model.joint(f"{ad}_tilt").id])
              for ad in ISTASYONLAR}
    yor = SENARYOLAR[senaryo]()
    kont = UcusKontrolcusu(model, govde)
    rng = np.random.default_rng(tohum)

    p0, _, _ = yor(0.0)
    data.qpos[jq:jq + 3] = p0
    data.act[:] = 0
    data.act[[model.actuator_actadr[i] for i in rotor]] = kont.m * G / 4   # askıda başla
    mujoco.mj_forward(model, data)   # xmat ilk adımdan önce dolsun
    dt = model.opt.timestep
    adim_kontrol = round(1 / (KONTROL_HZ * dt))
    adim_kayit = round(1 / (KAYIT_HZ * dt))
    adim_video = round(1 / (30 * dt))
    satirlar, kareler = [], []
    yaz = _video_yazici(model, senaryo) if video else None

    n_adim = int(yor.sure / dt)
    for k in range(n_adim):
        t = k * dt
        p = data.qpos[jq:jq + 3].copy()
        v = data.qvel[jv:jv + 3].copy()
        W = data.qvel[jv + 3:jv + 6].copy()           # gövde ekseninde açısal hız
        R = data.xmat[govde].reshape(3, 3).copy()
        if k % adim_kontrol == 0:
            pd, vd, ad = yor(t)
            f, _ = kont(p, v, R, W, pd, vd, ad)
            f = f * (1 + 0.015 * rng.standard_normal(4))
            data.ctrl[rotor] = np.clip(f, 0, PERVANE["itki_max"])
        data.xfrc_applied[govde, :3] = -0.5 * RHO * CDA * np.linalg.norm(v) * v
        # gimbal: şimdilik İDEAL nişan (motor modeli yok) — yalnızca görselleştirme için
        for ist, (qp, qt, dp, dtl) in gimbal.items():
            pan, tilt = nisan(ISTASYONLAR[ist], p)
            data.qpos[qp], data.qpos[qt] = math.radians(pan), math.radians(tilt)
            data.qvel[dp] = data.qvel[dtl] = 0
        if k % adim_kayit == 0:
            pd, _, _ = yor(t)
            q = data.qpos[jq + 3:jq + 7]
            itki = data.act[[model.actuator_actadr[i] for i in rotor]]
            satirlar.append([t, *p, *v, *q, *W, *itki, *pd])
        if yaz and k % adim_video == 0:
            mujoco.mj_forward(model, data)
            yaz(data)
        mujoco.mj_step(model, data)
    if yaz:
        yaz(None)
    return np.array(satirlar)


BASLIK = ["t", "x", "y", "z", "vx", "vy", "vz", "qw", "qx", "qy", "qz", "wx", "wy", "wz",
          "f0", "f1", "f2", "f3", "ref_x", "ref_y", "ref_z"]


def kaydet(senaryo, d):
    with open(KAYIT / f"drone_{senaryo}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(BASLIK)
        w.writerows(np.round(d, 6).tolist())


def ozet(d):
    t, p, v, q, f, ref = d[:, 0], d[:, 1:4], d[:, 4:7], d[:, 7:11], d[:, 14:18], d[:, 18:21]
    hiz = np.linalg.norm(v, axis=1)
    ivme = np.linalg.norm(np.gradient(v, t, axis=0), axis=1)
    # eğim: gövde z ekseninin düşeyle açısı; R[2,2] = 1 − 2(qx²+qy²)
    egim = np.degrees(np.arccos(np.clip(1 - 2 * (q[:, 1]**2 + q[:, 2]**2), -1, 1)))
    hata = np.linalg.norm(p - ref, axis=1)
    sonra = t > 3
    print(f"  süre {t[-1]:.0f} s | hız en çok {hiz.max():.2f} m/s, ort {hiz[sonra].mean():.2f} | "
          f"ivme en çok {ivme[sonra].max():.1f} m/s² | eğim en çok {egim.max():.1f}°")
    print(f"  pervane itkisi {f.min():.2f}–{f.max():.2f} N (sınır {PERVANE['itki_max']} N), "
          f"doyumda geçen süre %{100 * np.mean((f >= PERVANE['itki_max'] - 1e-3).any(1)):.1f}")
    print(f"  yörünge takip hatası RMS {1000 * np.sqrt(np.mean(hata[sonra]**2)):.0f} mm, "
          f"en çok {1000 * hata.max():.0f} mm")
    L, W, H = SINIF
    pay = min((L / 2 - np.abs(p[:, 0])).min(), (W / 2 - np.abs(p[:, 1])).min(), (H - p[:, 2]).min(), p[:, 2].min())
    print(f"  yükseklik {p[:, 2].min():.2f}–{p[:, 2].max():.2f} m | duvar/tavan/zemine en yakın {pay:.2f} m")
    for ad, (x, y) in ISTASYONLAR.items():
        r = np.linalg.norm(p[:, :2] - [x, y], axis=1)
        print(f"  {ad}: uzaklık {r.min():.2f}–{r.max():.2f} m, 4–8 m aralığında %{100 * np.mean((r >= 4) & (r <= 8)):.0f}")


def grafik(senaryo, d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t, p, v, q, f, ref = d[:, 0], d[:, 1:4], d[:, 4:7], d[:, 7:11], d[:, 14:18], d[:, 18:21]
    egim = np.degrees(np.arccos(np.clip(1 - 2 * (q[:, 1]**2 + q[:, 2]**2), -1, 1)))
    fig = plt.figure(figsize=(13, 7.5))
    ax = fig.add_subplot(1, 2, 1)
    L, W, _ = SINIF
    ax.add_patch(plt.Rectangle((-L / 2, -W / 2), L, W, fill=False, color="0.5"))
    for ad, (x, y) in ISTASYONLAR.items():
        ax.plot(x, y, "s", color="C3", ms=8)
        ax.annotate(ad, (x, y), xytext=(-30, 8), textcoords="offset points")
        for r in (4, 8):
            a = np.linspace(-math.pi / 2, math.pi / 2, 100)
            ax.plot(x + r * np.cos(a), y + r * np.sin(a), ":", color="C3", lw=0.7, alpha=0.6)
    xs = [xy[0] for xy in ISTASYONLAR.values()]; ys = [xy[1] for xy in ISTASYONLAR.values()]
    ax.plot(xs, ys, "-", color="C3", lw=1, alpha=0.5)
    ax.plot(ref[:, 0], ref[:, 1], "--", color="0.6", lw=1, label="istenen yörünge")
    sc = ax.scatter(p[:, 0], p[:, 1], c=np.linalg.norm(v, axis=1), s=2, cmap="viridis")
    fig.colorbar(sc, ax=ax, label="hız (m/s)", shrink=0.7)
    ax.set(xlim=(-L / 2, 2), ylim=(-W / 2, W / 2), aspect="equal", xlabel="x (m)", ylabel="y (m)",
           title=f"Üstten — {senaryo}\n(noktalı yaylar: istasyonlardan 4 ve 8 m)")
    ax.legend(loc="lower right", fontsize=8)
    for i, (veri, et) in enumerate([(np.linalg.norm(v, axis=1), "hız (m/s)"), (p[:, 2], "yükseklik (m)"),
                                     (egim, "eğim (°)"), (f, "pervane itkisi (N)")]):
        a = fig.add_subplot(4, 2, 2 * i + 2)
        a.plot(t, veri, lw=0.8)
        a.set_ylabel(et, fontsize=9); a.grid(alpha=0.3)
        if i == 3:
            a.axhline(PERVANE["itki_max"], color="C3", lw=0.8, ls="--"); a.set_xlabel("zaman (s)")
    fig.tight_layout()
    fig.savefig(KAYIT / f"drone_{senaryo}.png", dpi=110)


def _video_yazici(model, senaryo):
    import imageio.v2 as imageio
    from PIL import Image
    ust = mujoco.Renderer(model, 540, 960)
    goz = mujoco.Renderer(model, 300, 480)
    opt = mujoco.MjvOption(); opt.geomgroup[3] = 0
    kam = mujoco.MjvCamera()
    kam.distance, kam.azimuth, kam.elevation = 10.5, 55, -32
    yaz = imageio.get_writer(KAYIT / f"drone_{senaryo}.mp4", fps=30, codec="libx264", quality=7,
                             macro_block_size=8)

    def kare(data):
        if data is None:
            yaz.close(); ust.close(); goz.close(); return
        # bakış noktası istasyonların ortası ile drone arasında: ikisi de kadrajda kalsın
        kam.lookat[:] = 0.5 * np.array([-8.0, 0, 1.4]) + 0.5 * data.xpos[model.body("drone").id]
        ust.update_scene(data, kam, scene_option=opt)
        tuval = np.zeros((840, 960, 3), np.uint8)
        tuval[:540] = ust.render()
        for n, ad in enumerate(ISTASYONLAR):
            goz.update_scene(data, f"{ad}_kamera")
            g = goz.render().astype(float) @ [0.299, 0.587, 0.114]
            tuval[540:, 480 * n:480 * (n + 1)] = g.astype(np.uint8)[..., None]
        yaz.append_data(tuval)
    return kare


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("senaryo", nargs="*", default=list(SENARYOLAR), choices=list(SENARYOLAR))
    ap.add_argument("--video", action="store_true")
    a = ap.parse_args()
    for s in a.senaryo:
        print(f"[{s}]")
        d = ucur(s, video=a.video)
        kaydet(s, d); ozet(d); grafik(s, d)
