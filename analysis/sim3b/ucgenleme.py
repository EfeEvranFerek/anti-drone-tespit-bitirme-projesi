"""Üçgenleme ve hata–mesafe analizi (gimbal_takip.py kayıtlarından).

Her tetik anında iki istasyonun ölçümü: tespit edilen piksel (u, v) + o anda kilitlenen enkoder açıları.
  yön (dünyada) = R(pan_enc, tilt_enc) · kamera ışını(u, v)
  konum        = iki ışının birbirine en yakın iki noktasının ortası
Gerçek konum (drone gövde merkezi) ile karşılaştırılır.

Hata kaynaklarını ayırmak için aynı kareler üç kez çözülür:
  tam sistem      : enkoder açısı + tespit edilen piksel
  yalnız tespit   : GERÇEK eksen açısı + tespit edilen piksel      → tespit (ağırlık merkezi) hatası
  yalnız enkoder  : enkoder açısı + drone merkezinin kusursuz izdüşümü → enkoder hatası
Monte Carlo: aynı hata büyüklükleriyle 4–8 m alanında binlerce sanal ölçüm → hata–mesafe eğrisi
ve analitik model σ_Z ≈ Z²·σ_θ / B ile karşılaştırma.

Kabuller: istasyon konumları, kamera iç parametreleri ve hand–eye ilişkisi KUSURSUZ biliniyor; iki kamera
aynı anda pozlanıyor; pozlama sırasındaki hareket bulanıklığı yok. Bunlar ileriki adımlarda hata olarak eklenecek.

Çalıştırma:  python ucgenleme.py sekiz rastgele
"""
import argparse
import math

import numpy as np

from gimbal_takip import CX, CY, F_PX, KAYIT, ZT, kamera_R
from parcalar import ENKODER
from sinif import ISTASYONLAR

KAMERA_ONDE = 0.028      # kamera merkezi tilt ekseninin 28 mm önünde (istasyon.py: lens önü)
IST = {ad: np.array([x, y, 0.0]) for ad, (x, y) in ISTASYONLAR.items()}
ORTA = np.mean(list(IST.values()), axis=0) + [0, 0, ZT]
BAZ = np.linalg.norm(IST["ist2"] - IST["ist1"])


def isin(ad, pan, tilt, u, v):
    R = kamera_R(pan, tilt)
    o = IST[ad] + [0, 0, ZT] + R @ np.array([0, 0, -KAMERA_ONDE])  # kamera -z'ye bakar → öne = R·(0,0,-1)
    d = R @ np.array([(u - CX) / F_PX, -(v - CY) / F_PX, -1.0])
    return o, d / np.linalg.norm(d)


def izdusum(ad, pan, tilt, p):
    """Gerçek noktayı (p) kameranın görüntüsüne düşür → (u, v)."""
    o, _ = isin(ad, pan, tilt, CX, CY)
    c = kamera_R(pan, tilt).T @ (p - o)
    return CX + F_PX * c[0] / -c[2], CY - F_PX * c[1] / -c[2]


def kesistir(o1, d1, o2, d2):
    """İki ışının en yakın noktalarının ortası ve aralarındaki uzaklık (kaçıklık)."""
    w = o1 - o2
    a, b, c, d, e = d1 @ d1, d1 @ d2, d2 @ d2, d1 @ w, d2 @ w
    den = a * c - b * b
    s, t = (b * e - c * d) / den, (a * e - b * d) / den
    p1, p2 = o1 + s * d1, o2 + t * d2
    return (p1 + p2) / 2, np.linalg.norm(p1 - p2)


def coz(senaryo):
    k = np.load(KAYIT / f"takip_{senaryo}.npz")["kare"]
    # sütunlar: t, istasyon, u, v, enc_pan, enc_tilt, q_pan, q_tilt, ideal_pan, ideal_tilt, px, py, pz, mod, kenar
    a, b = k[k[:, 1] == 0], k[k[:, 1] == 1]
    assert np.allclose(a[:, 0], b[:, 0])
    # iki istasyon da takipte, drone iki görüntüde de bulundu ve görüntü kenarına değmiyor (kesik leke)
    gecerli = (~np.isnan(a[:, 2]) & ~np.isnan(b[:, 2]) & (a[:, 13] == 1) & (b[:, 13] == 1)
               & (a[:, 14] == 0) & (b[:, 14] == 0))
    a, b = a[gecerli], b[gecerli]
    sonuc = {"t": a[:, 0], "gercek": a[:, 10:13]}
    for tur in ("tam", "tespit", "enkoder"):
        tahmin, kacik = [], []
        for ra, rb in zip(a, b):
            p = ra[10:13]
            isinlar = []
            for ad, r in (("ist1", ra), ("ist2", rb)):
                if tur == "tam":
                    aci, uv = r[4:6], r[2:4]
                elif tur == "tespit":
                    aci, uv = r[6:8], r[2:4]
                else:
                    aci, uv = r[4:6], izdusum(ad, r[6], r[7], p)
                isinlar += list(isin(ad, aci[0], aci[1], *uv))
            q, s = kesistir(*isinlar)
            tahmin.append(q); kacik.append(s)
        sonuc[tur] = np.array(tahmin); sonuc[tur + "_kacik"] = np.array(kacik)
    return sonuc


def ayristir(gercek, tahmin):
    """Hata vektörünü derinlik (bazın ortasından bakış yönü) ve yanal bileşenlere ayır."""
    e = tahmin - gercek
    yon = gercek - ORTA; menzil = np.linalg.norm(yon, axis=1); yon /= menzil[:, None]
    derin = np.sum(e * yon, axis=1)
    yanal = np.linalg.norm(e - derin[:, None] * yon, axis=1)
    return menzil, np.linalg.norm(e, axis=1), derin, yanal


# ---------------------------------------------------------------- Monte Carlo
def monte_carlo(sigma_px, n_nokta=400, n_tekrar=200, tohum=11):
    """4–8 m alanında rastgele noktalar; her ışına enkoder (nicemleme + gürültü + LUT kalanı) ve
    piksel gürültüsü eklenir. Döner: menzil, 3B hata RMS, derinlik hatası RMS (nokta başına)."""
    rng = np.random.default_rng(tohum)
    adim = 2 * math.pi / 2 ** ENKODER["bit"]
    sig = math.radians(ENKODER["gurultu_derece"])
    A = np.radians(ENKODER["harmonik_derece"]) * ENKODER["lut_kalan"]
    menzil_h, hata_h, derin_h = [], [], []
    while len(menzil_h) < n_nokta:
        p = np.array([rng.uniform(-4.5, 0.5), rng.uniform(-3, 3), rng.uniform(1.4, 3.2)])
        r = np.linalg.norm(p - ORTA)
        if not 4 <= r <= 8.5:
            continue
        hatalar = []
        for _ in range(n_tekrar):
            isinlar = []
            for ad in IST:
                d = p - IST[ad] - [0, 0, ZT]
                pan, tilt = math.atan2(d[1], d[0]), -math.atan2(d[2], math.hypot(d[0], d[1]))
                faz = rng.uniform(0, 2 * math.pi, 4)     # her kurulumda mıknatıs kaçıklığı farklı
                olc = []
                for j, q in enumerate((pan, tilt)):
                    h = A[0] * math.sin(q + faz[2 * j]) + A[1] * math.sin(2 * q + faz[2 * j + 1])
                    olc.append(round((q + h + sig * rng.standard_normal()) / adim) * adim)
                u, v = izdusum(ad, pan, tilt, p)
                u += sigma_px * rng.standard_normal(); v += sigma_px * rng.standard_normal()
                isinlar += list(isin(ad, olc[0], olc[1], u, v))
            hatalar.append(kesistir(*isinlar)[0] - p)
        hatalar = np.array(hatalar)
        yon = (p - ORTA) / r
        menzil_h.append(r)
        hata_h.append(np.sqrt(np.mean(np.sum(hatalar**2, 1))))
        derin_h.append(np.sqrt(np.mean((hatalar @ yon) ** 2)))
    return np.array(menzil_h), np.array(hata_h), np.array(derin_h)


def kutula(x, y, kenar):
    orta, rms = [], []
    for a, b in zip(kenar[:-1], kenar[1:]):
        m = (x >= a) & (x < b)
        if m.sum() >= 5:
            orta.append((a + b) / 2); rms.append(np.sqrt(np.mean(y[m] ** 2)))
    return np.array(orta), np.array(rms)


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument("senaryo", nargs="*", default=["sekiz", "rastgele", "uzak", "izgara"])
    arg = ap.parse_args()
    print(f"baz {BAZ:.2f} m, odak {F_PX:.0f} px (1 px = {math.degrees(1 / F_PX):.4f}°)")

    tum = {}
    for s in arg.senaryo:
        r = coz(s)
        tum[s] = r
        print(f"[{s}] {len(r['t'])} kare (iki istasyon da takipte)")
        for tur, ad in (("tam", "tam sistem"), ("tespit", "yalnız tespit"), ("enkoder", "yalnız enkoder")):
            menzil, e3, derin, yanal = ayristir(r["gercek"], r[tur])
            print(f"  {ad:15s}: 3B hata RMS {1000 * np.sqrt(np.mean(e3**2)):5.1f} mm, en çok {1000 * e3.max():5.1f} | "
                  f"derinlik ort {1000 * derin.mean():+5.1f} RMS {1000 * np.sqrt(np.mean(derin**2)):5.1f} | "
                  f"yanal RMS {1000 * np.sqrt(np.mean(yanal**2)):4.1f} mm | ışın kaçıklığı ort "
                  f"{1000 * r[tur + '_kacik'].mean():.1f} mm")
        np.savetxt(KAYIT / f"ucgenleme_{s}.csv",
                   np.column_stack([r["t"], r["gercek"], r["tam"], r["tam_kacik"]]), delimiter=",",
                   header="t,gercek_x,gercek_y,gercek_z,tahmin_x,tahmin_y,tahmin_z,isin_kacikligi", comments="",
                   fmt="%.6f")

    # tespit kaynaklı piksel gürültüsü: "yalnız tespit" artıklarının yanal bileşeninden geri hesap
    birlesik = {k: np.concatenate([tum[s][k] for s in tum]) for k in ("gercek", "tam", "tespit", "enkoder")}
    menzil, _, _, yanal = ayristir(birlesik["gercek"], birlesik["tespit"])
    sigma_px = np.sqrt(np.mean((yanal / menzil) ** 2) / 2) * F_PX * math.sqrt(2)
    print(f"tespitten çıkarılan eşdeğer piksel hatası σ ≈ {sigma_px:.2f} px (ağırlık merkezi kayması dahil)")

    print("Monte Carlo çalışıyor...")
    # tespit hatası piksel gürültüsü gibi davranmıyor: drone'un 3B biçiminden gelen ağırlık merkezi kayması
    # mesafeyle büyümüyor. Bu yüzden Monte Carlo ve analitik eğri yalnız enkoder hatasını taşır.
    mc_r0, mc_e0, mc_d0 = monte_carlo(0.0, n_nokta=300, n_tekrar=150)

    # analitik: σ_Z ≈ Z² σ_θ / B ; σ_θ = tek ışının açı hatası
    sig_enc = math.sqrt((2 * math.pi / 2 ** ENKODER["bit"]) ** 2 / 12 + math.radians(ENKODER["gurultu_derece"]) ** 2
                        + 0.5 * sum((math.radians(a) * ENKODER["lut_kalan"]) ** 2 for a in ENKODER["harmonik_derece"]))
    Z = np.linspace(4, 8.5, 50)

    fig, ax = plt.subplots(1, 2, figsize=(14, 5.6))
    kenar = np.arange(4.0, 8.75, 0.5)
    for tur, renk, et in (("tam", "C0", "simülasyon: tam sistem"), ("tespit", "C2", "simülasyon: yalnız tespit"),
                          ("enkoder", "C1", "simülasyon: yalnız enkoder")):
        m, e3, derin, _ = ayristir(birlesik["gercek"], birlesik[tur])
        if tur == "tam":
            ax[0].plot(m, 1000 * e3, ".", ms=1, color=renk, alpha=0.25)
        o, rms = kutula(m, e3, kenar)
        ax[0].plot(o, 1000 * rms, "o-", color=renk, label=et)
    o, rms = kutula(mc_r0, mc_e0, kenar)
    ax[0].plot(o, 1000 * rms, "^:", color="C4", label="Monte Carlo (yalnız AS5600)")
    ax[0].plot(Z, 1000 * math.sqrt(2) * Z**2 * sig_enc / BAZ, "k-", lw=0.8,
               label=r"analitik $\sqrt{2}\,Z^2\sigma_\theta/B$ (iki ışın, yalnız AS5600)")
    ax[0].set(xlabel="bazın ortasından uzaklık Z (m)", ylabel="3B konum hatası (mm)",
              title=f"Hata–mesafe: B = {BAZ:.0f} m, 8 mm lens, AS5600 + LUT")
    ax[0].set_ylim(0, None); ax[0].grid(alpha=0.3); ax[0].legend(fontsize=8)

    for s, r in tum.items():
        e = r["tam"] - r["gercek"]
        ax[1].plot(r["t"], 1000 * np.linalg.norm(e, axis=1), lw=0.6, label=s)
    ax[1].set(xlabel="zaman (s)", ylabel="3B konum hatası (mm)", title="Zaman içinde hata (tam sistem)")
    ax[1].grid(alpha=0.3); ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(KAYIT / "hata_mesafe.png", dpi=115)
    print("enkoder σ_θ = %.4f° → analitik (√2·Z²σ/B) 8 m'de %.1f mm"
          % (math.degrees(sig_enc), 1000 * math.sqrt(2) * 64 * sig_enc / BAZ))
    for z in (4, 6, 8):
        m = np.abs(mc_r0 - z) < 0.3
        print(f"  Monte Carlo (yalnız AS5600) {z} m: 3B RMS {1000 * np.sqrt(np.mean(mc_e0[m] ** 2)):.1f} mm, "
              f"derinlik RMS {1000 * np.sqrt(np.mean(mc_d0[m] ** 2)):.1f} mm")
