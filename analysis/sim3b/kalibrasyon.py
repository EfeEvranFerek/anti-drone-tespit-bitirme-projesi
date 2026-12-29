"""Kalibrasyon (kurulum) hatalarının konum hatasına etkisi.

Simülasyondaki dünya kusursuz; dizüstü ise dünyayı kalibrasyonla ÖLÇTÜĞÜ haliyle bilir. Burada dizüstünün
bildiği model kusursuz modelden parcalar.KALIBRASYON'daki 1σ hatalarla saptırılır ve üçgenleme o modelle
yapılır. Bu hatalar her kurulumda bir kez oluşur ve ölçüm boyunca sabit kalır (gürültü değil, YANLILIK):
aynı noktadaki 30 karenin ortalaması onları silmez — deney protokolündeki başarı ölçütü tam bunu yakalar.

İki veri:
  uçuş   : gimbal_takip.py kayıtları (gerçek tespit + enkoder + gimbal hareketi), 4,2–6,7 m
  Monte Carlo: 4–8,5 m alanında rastgele noktalar, kusursuz nişan + AS5600 modeli (tespit hatası yok)
Her biri için: (1) her kaynağın TEK BAŞINA etkisi, (2) hepsi birlikte, 200 farklı kurulum.

Kalibrasyon yöntemi de modellenir: yaw ve tilt sıfırı LED'e karşılıklı bakışla bulunur. Bu, bakış
yönündeki merkez / hand–eye / eğim hatalarını yutar; drone o yönden ne kadar uzaktaysa o kadar az yutar.

Çalıştırma:  python kalibrasyon.py
"""
import math
import warnings

import numpy as np

warnings.filterwarnings("ignore", "All-NaN slice")

from gimbal_takip import CX, CY, F_PX, KAYIT, ZT, C0
from parcalar import ENKODER, KALIBRASYON
from sinif import ISTASYONLAR
from ucgenleme import KAMERA_ONDE, ORTA, BAZ, kutula

ADLAR = list(ISTASYONLAR)
IST = np.array([[x, y, 0.0] for x, y in ISTASYONLAR.values()])
RAD = math.pi / 180


# ---------------------------------------------------------------- vektörel dönmeler
def Rz(a):
    c, s = np.cos(a), np.sin(a); o, l = np.zeros_like(a), np.ones_like(a)
    return np.stack([np.stack([c, -s, o], -1), np.stack([s, c, o], -1), np.stack([o, o, l], -1)], -2)


def Ry(a):
    c, s = np.cos(a), np.sin(a); o, l = np.zeros_like(a), np.ones_like(a)
    return np.stack([np.stack([c, o, s], -1), np.stack([o, l, o], -1), np.stack([-s, o, c], -1)], -2)


def Rx(a):
    c, s = np.cos(a), np.sin(a); o, l = np.zeros_like(a), np.ones_like(a)
    return np.stack([np.stack([l, o, o], -1), np.stack([o, c, -s], -1), np.stack([o, s, c], -1)], -2)


# ---------------------------------------------------------------- kurulum
def kurulum(rng, n, kaynaklar):
    """n kurulum çiz; yalnız 'kaynaklar'daki hatalar açık. Her parametre (n, 2 istasyon) ya da (n, 2, 3)."""
    def s(ad):
        return KALIBRASYON[ad]["sigma"] if ad in kaynaklar else 0.0
    z = lambda *sh: rng.standard_normal((n, 2) + sh)
    K = dict(
        konum=np.zeros((n, 2, 3)),
        yaw=np.zeros((n, 2)), pitch=z() * s("egim") * RAD, roll=z() * s("egim") * RAD,
        tilt0=np.zeros((n, 2)), dik=z() * s("eksen_dikligi") * RAD,
        odak=z() * s("odak") / 100, cx=z() * s("merkez"), cy=z() * s("merkez"),
        he=z(3) * s("hand_eye") * RAD,
        gecikme=np.full((n, 2), s("enkoder_gecikme")),   # sabit gecikme (düzeltilmemiş)
    )
    # baz ve yükseklik hatası yalnız göreli konumda anlamlı: ist2'ye yüklenir
    yon = (IST[1] - IST[0]) / BAZ
    K["konum"][:, 1] += (rng.standard_normal(n) * s("baz"))[:, None] * yon
    K["konum"][:, 1, 2] += rng.standard_normal(n) * s("yukseklik")
    # karşılıklı bakış: yaw ve tilt sıfırı, öbür istasyonun LED'i doğru görünecek şekilde ayarlanır; bu, o
    # yöndeki merkez / hand–eye / eğim hatalarını yutar. Kalan: bakışın kendi ölçüm hatası (yaw, tilt_sifir).
    karsilikli_bakis(K, n)
    K["yaw"] += z() * s("yaw") * RAD
    K["tilt0"] += z() * s("tilt_sifir") * RAD
    return K


def _az_el(d):
    return np.arctan2(d[:, 1], d[:, 0]), np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1]))


def karsilikli_bakis(K, n):
    for i, j in ((0, 1), (1, 0)):
        led = IST[j] + K["konum"][0, j] * 0 + [0, 0, ZT]   # LED öbür istasyonun gimbal merkezinde (gerçek yer)
        r = led - IST[i] - [0, 0, ZT]
        pan = np.full(1, math.atan2(r[1], r[0])); tilt = np.full(1, -math.atan2(r[2], math.hypot(r[0], r[1])))
        u, v = izdusum(i, pan, tilt, led[None])
        az_t, el_t = _az_el((led - IST[i] - [0, 0, ZT])[None])
        for _ in range(3):
            for k in range(n):
                o, d = isin(i, pan, tilt, u, v, K, k)
                # dizüstünün bildiği iki istasyon konumuyla LED yönü
                hedef = IST[j] + K["konum"][k, j] + [0, 0, ZT] - o
                az_b, el_b = _az_el(d)
                az_h, el_h = _az_el(hedef)
                K["yaw"][k, i] -= (az_b - az_h)[0]
                K["tilt0"][k, i] += (el_b - el_h)[0]


def isin(i, pan, tilt, u, v, K, k):
    """i. istasyonun, k. kurulum modeliyle ışınları (vektörel, N kare)."""
    n = len(pan)
    f = lambda a: np.full(n, a)
    Rst = Rz(f(K["yaw"][k, i])) @ Ry(f(K["pitch"][k, i])) @ Rx(f(K["roll"][k, i]))
    Rhe = Rx(f(K["he"][k, i, 0])) @ Ry(f(K["he"][k, i, 1])) @ Rz(f(K["he"][k, i, 2]))
    R = Rst @ Rz(pan) @ Rx(f(K["dik"][k, i])) @ Ry(tilt + K["tilt0"][k, i]) @ C0 @ Rhe
    o = IST[i] + K["konum"][k, i] + [0, 0, ZT] + R @ np.array([0, 0, -KAMERA_ONDE])
    fx = F_PX * (1 + K["odak"][k, i])
    c = np.stack([(u - CX - K["cx"][k, i]) / fx, -(v - CY - K["cy"][k, i]) / fx, -np.ones(n)], -1)
    d = np.einsum("nij,nj->ni", R, c)
    return o, d / np.linalg.norm(d, axis=1, keepdims=True)


def kesistir(o1, d1, o2, d2):
    w = o1 - o2
    a, b, c = (d1 * d1).sum(1), (d1 * d2).sum(1), (d2 * d2).sum(1)
    d, e = (d1 * w).sum(1), (d2 * w).sum(1)
    den = a * c - b * b
    s, t = (b * e - c * d) / den, (a * e - b * d) / den
    return (o1 + s[:, None] * d1 + o2 + t[:, None] * d2) / 2


def izdusum(i, pan, tilt, p):
    """Kusursuz modelde p noktasının pikseli (vektörel)."""
    R = Rz(pan) @ Ry(tilt) @ C0
    o = IST[i] + [0, 0, ZT] + R @ np.array([0, 0, -KAMERA_ONDE])
    c = np.einsum("nji,nj->ni", R, p - o)
    return CX + F_PX * c[:, 0] / -c[:, 2], CY - F_PX * c[:, 1] / -c[:, 2]


# ---------------------------------------------------------------- veri
UCUSLAR = ("sekiz", "rastgele", "uzak", "izgara")


def ucus_verisi(senaryolar=UCUSLAR):
    kayit = []
    for s in senaryolar:
        if not (KAYIT / f"takip_{s}.npz").exists():
            continue
        z = np.load(KAYIT / f"takip_{s}.npz")
        k, h = z["kare"], z["hizli"]
        a, b = k[k[:, 1] == 0], k[k[:, 1] == 1]
        ok = (~np.isnan(a[:, 2]) & ~np.isnan(b[:, 2]) & (a[:, 13] == 1) & (b[:, 13] == 1)
              & (a[:, 14] == 0) & (b[:, 14] == 0))
        a, b = a[ok], b[ok]
        w = np.gradient(h[:, 1:5], h[:, 0], axis=0)        # eksen hızları (1 kHz)
        wt = np.stack([np.interp(a[:, 0], h[:, 0], w[:, j]) for j in range(4)], 1)
        kayit.append(dict(t=a[:, 0], p=a[:, 10:13], uv=[a[:, 2:4], b[:, 2:4]], enc=[a[:, 4:6], b[:, 4:6]],
                          q=[a[:, 6:8], b[:, 6:8]], w=[wt[:, 0:2], wt[:, 2:4]]))
    return {k: (np.concatenate([d[k] for d in kayit]) if k in ("p", "t") else
                [np.concatenate([d[k][i] for d in kayit]) for i in range(2)]) for k in kayit[0]}


def mc_verisi(rng, n=4000, noktalar=None, sigma_px=0.0):
    """Kusursuz nişanlı sanal ölçümler: AS5600 modeli + isteğe bağlı piksel hatası (tespit)."""
    if noktalar is None:
        p = []
        while len(p) < n:
            q = np.array([rng.uniform(-4.5, 0.5), rng.uniform(-3, 3), rng.uniform(1.4, 3.2)])
            if 4 <= np.linalg.norm(q - ORTA) <= 8.5:
                p.append(q)
        p = np.array(p)
    else:
        p = np.asarray(noktalar, float); n = len(p)
    adim = 2 * math.pi / 2 ** ENKODER["bit"]
    A = np.radians(ENKODER["harmonik_derece"]) * ENKODER["lut_kalan"]
    sig = math.radians(ENKODER["gurultu_derece"])
    d = {"p": p, "uv": [], "enc": [], "q": [], "w": []}
    for i in range(2):
        r = p - IST[i] - [0, 0, ZT]
        q = np.stack([np.arctan2(r[:, 1], r[:, 0]), -np.arctan2(r[:, 2], np.hypot(r[:, 0], r[:, 1]))], 1)
        faz = rng.uniform(0, 2 * math.pi, (n, 2, 2))
        h = A[0] * np.sin(q + faz[..., 0]) + A[1] * np.sin(2 * q + faz[..., 1])
        enc = np.round((q + h + sig * rng.standard_normal(q.shape)) / adim) * adim
        uv = np.column_stack(izdusum(i, q[:, 0], q[:, 1], p)) + sigma_px * rng.standard_normal((n, 2))
        d["q"].append(q); d["enc"].append(enc); d["uv"].append(uv)
        d["w"].append(np.zeros_like(q))
    return d


def hata(veri, K, k, olcum=True):
    """k. kurulumla üçgenleme hatası (N,). olcum=False: kusursuz açı + kusursuz piksel (yalnız kalibrasyon)."""
    return np.linalg.norm(tahmin(veri, K, k, olcum) - veri["p"], axis=1)


def tahmin(veri, K, k, olcum=True):
    """k. kurulum modeliyle üçgenlenen konumlar (N, 3)."""
    isinlar = []
    for i in range(2):
        if olcum:
            aci, uv = veri["enc"][i] + veri["w"][i] * K["gecikme"][k, i], veri["uv"][i]
        else:
            aci = veri["q"][i] + veri["w"][i] * K["gecikme"][k, i]
            uv = np.column_stack(izdusum(i, veri["q"][i][:, 0], veri["q"][i][:, 1], veri["p"]))
        isinlar += list(isin(i, aci[:, 0], aci[:, 1], uv[:, 0], uv[:, 1], K, k))
    return kesistir(*isinlar)


def menzil(veri):
    return np.linalg.norm(veri["p"] - ORTA, axis=1)


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(5)
    ucus = ucus_verisi()
    mc = mc_verisi(rng)
    r_mc = menzil(mc)
    N_KUR = 200
    print(f"uçuş: {len(ucus['p'])} kare, menzil {menzil(ucus).min():.1f}–{menzil(ucus).max():.1f} m | "
          f"Monte Carlo: {len(mc['p'])} nokta")

    # --- her kaynak tek başına (kusursuz ölçüm + yalnız o kalibrasyon hatası)
    satir = []
    print("\nTek başına etkisi (200 kurulumun RMS'i; kusursuz ölçüm + yalnız bu hata):")
    print(f"  {'kaynak':16s} {'1σ':>10s}   uçuş  |  MC 4 m   6 m   8 m  (mm)")
    for ad, p in KALIBRASYON.items():
        K = kurulum(rng, N_KUR, {ad})
        eu = np.array([hata(ucus, K, k, olcum=False) for k in range(N_KUR)])
        em = np.array([hata(mc, K, k, olcum=False) for k in range(N_KUR)])
        mcz = [1000 * np.sqrt(np.mean(em[:, np.abs(r_mc - z) < 0.3] ** 2)) for z in (4, 6, 8)]
        sig = p["sigma"] * (1000 if p["birim"] in ("m", "s") else 1)
        birim = {"m": "mm", "s": "ms"}.get(p["birim"], p["birim"])
        ucus_rms = 1000 * np.sqrt(np.mean(eu**2))
        satir.append((ad, ucus_rms, *mcz))
        print(f"  {ad:16s} {sig:6.2f} {birim:3s}  {ucus_rms:6.1f} | {mcz[0]:6.1f} {mcz[1]:5.1f} {mcz[2]:5.1f}")

    # --- hepsi birlikte, gerçek ölçümlerle
    tum = set(KALIBRASYON)
    K = kurulum(rng, N_KUR, tum)
    K0 = kurulum(rng, 1, set())
    e0_u = hata(ucus, K0, 0)
    eu = np.array([hata(ucus, K, k) for k in range(N_KUR)])
    e0_m = np.array([hata(mc, K0, 0)])
    em = np.array([hata(mc, K, k) for k in range(N_KUR)])
    kur_rms = 1000 * np.sqrt(np.mean(eu**2, axis=1))      # kurulum başına uçuş RMS'i
    print(f"\nUçuş, gerçek ölçümler (tespit + AS5600 + gimbal):")
    print(f"  kalibrasyon kusursuz : RMS {1000 * np.sqrt(np.mean(e0_u**2)):.1f} mm")
    print(f"  + bütün kalibrasyon  : kurulumların ortancası {np.median(kur_rms):.1f} mm, "
          f"%90'ı {np.percentile(kur_rms, 90):.1f} mm altında, en kötü {kur_rms.max():.1f} mm")
    for z in (4, 6, 8):
        m = np.abs(r_mc - z) < 0.3
        print(f"  MC {z} m (AS5600 + kalibrasyon): RMS {1000 * np.sqrt(np.mean(em[:, m] ** 2)):.1f} mm "
              f"(kalibrasyonsuz {1000 * np.sqrt(np.mean(e0_m[:, m] ** 2)):.1f})")

    # --- grafik
    fig, ax = plt.subplots(1, 2, figsize=(14.5, 5.8), gridspec_kw=dict(width_ratios=[1.15, 1]))
    kenar = np.arange(4.0, 8.75, 0.5)
    o, r0 = kutula(r_mc, e0_m[0], kenar)
    ax[0].plot(o, 1000 * r0, "^:", color="C4", label="AS5600, kalibrasyon kusursuz")
    rms_k = np.array([[np.sqrt(np.mean(em[k, (r_mc >= a) & (r_mc < b)] ** 2)) for a, b in zip(kenar[:-1], kenar[1:])]
                      for k in range(N_KUR)])
    orta = (kenar[:-1] + kenar[1:]) / 2
    ax[0].fill_between(orta, 1000 * np.percentile(rms_k, 10, 0), 1000 * np.percentile(rms_k, 90, 0),
                       color="C3", alpha=0.2, label="AS5600 + kalibrasyon: kurulumların %10–90'ı")
    ax[0].plot(orta, 1000 * np.median(rms_k, 0), "s-", color="C3", label="AS5600 + kalibrasyon: ortanca kurulum")
    ru = menzil(ucus)
    o, r1 = kutula(ru, e0_u, kenar)
    ax[0].plot(o, 1000 * r1, "o-", color="C0", label="uçuş (tespit dahil), kalibrasyon kusursuz")
    rku = np.array([[np.sqrt(np.mean(eu[k, (ru >= a) & (ru < b)] ** 2)) if ((ru >= a) & (ru < b)).sum() > 5 else np.nan
                     for a, b in zip(kenar[:-1], kenar[1:])] for k in range(N_KUR)])
    ax[0].plot(orta, 1000 * np.nanmedian(rku, 0), "o--", color="C0", label="uçuş (tespit dahil) + kalibrasyon, ortanca")
    ax[0].set(xlabel="bazın ortasından uzaklık Z (m)", ylabel="3B konum hatası RMS (mm)",
              title="Kalibrasyon hatalarıyla hata–mesafe (B = 5 m)")
    ax[0].set_ylim(0, None); ax[0].grid(alpha=0.3); ax[0].legend(fontsize=8, loc="upper left")

    sira = sorted(satir, key=lambda x: x[4])
    y = np.arange(len(sira))
    ax[1].barh(y - 0.2, [s[4] for s in sira], 0.4, color="C3", label="8 m (Monte Carlo)")
    ax[1].barh(y + 0.2, [s[2] for s in sira], 0.4, color="C1", label="4 m (Monte Carlo)")
    ax[1].set_yticks(y, [f"{s[0]}  ({KALIBRASYON[s[0]]['sigma'] * (1000 if KALIBRASYON[s[0]]['birim'] in ('m', 's') else 1):g} "
                         f"{ {'m': 'mm', 's': 'ms'}.get(KALIBRASYON[s[0]]['birim'], KALIBRASYON[s[0]]['birim'])})"
                         for s in sira], fontsize=8)
    ax[1].axvline(1000 * r0[np.argmin(np.abs(o - 8.0))] if False else 0, color="k", lw=0)
    ax[1].set(xlabel="tek başına 3B hata RMS (mm)", title="Her kalibrasyon hatasının tek başına etkisi (1σ)")
    ax[1].grid(alpha=0.3, axis="x"); ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(KAYIT / "kalibrasyon.png", dpi=115)
