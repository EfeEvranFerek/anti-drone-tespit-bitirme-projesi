"""Deney protokolündeki başarı ölçütünün nihai sistemde sanal denemesi (13 noktalı ızgara uçuşu).

Deney protokolü ("Başarı ölçütü"): her noktanın sabit sapması çıkarılmış ortalama
derinlik hatası e_i, o noktada modelin beklediği hataya bölünür:  n_i = e_i / σ_i
  1. model ölçeği doğru:  RMS(n_i) bandın içinde (tek baz, 13–14 nokta için ~0,64–1,28)
  2. aykırı nokta yok:    |n_i| > 3 olan en fazla 1 nokta
Burada:
  e_i  : simülasyonda drone noktada asılıyken (yerleşmeden sonraki ~2 s, ~120 kare) ölçülen konumların
         ortalamasının hatası, bazın ortasından bakış yönündeki bileşen (derinlik)
  σ_i  : bağımsız hata modeli — Monte Carlo: AS5600 + kalibrasyon hataları + tespit (u 0,87 / v 0,30 px,
         asılı duruşta ayrı görüntü denemesinden ölçülen ağırlık merkezi sapması), noktada 60 karelik ortalama (eksen titremesi ızgara
         uçuşundan), aynı noktada 300 farklı kurulum; modelden de aynı
         ağırlıklı sabit sapma çıkarılır (yoksa ortak kalibrasyon kayması σ_i'yi şişirir)
Kurulum hataları her denemede farklı çizilir; ölçütün kaç kurulumda "geçti" dediği raporlanır.
Model doğruysa bu oran yüksek (protokolde ~%95) olmalı.

Çalıştırma:  python basari_olcutu.py      (önce gimbal_takip.py izgara)
"""
import math

import numpy as np

from drone_ucus import IZGARA, Izgara
from gimbal_takip import KAYIT
from kalibrasyon import KALIBRASYON, kurulum, tahmin, ucus_verisi
from ucgenleme import ORTA

TESPIT_PX = np.array([0.87, 0.30])   # asılı drone için tespit sapması σ (u, v), ayrı görüntü denemesi:
                                     # 300 görünüş, eğim ±3°, rastgele yön, sensör gürültüsü + MJPG dahil
BANT = (0.64, 1.28)      # protokol: tek baz, 13–14 nokta için RMS(n_i) bandı
YERLESME = 1.0           # s — noktaya varıştan sonra beklenen yerleşme


TITREME = np.radians([0.041, 0.026])   # asılı kalırken eksen açısı titremesi std (pan, tilt), ızgara uçuşundan
N_KARE = 60              # modelde nokta başına ortalanan kare


def mc_ortalama(rng, K, k, noktalar):
    """Bir kurulum için her noktada N_KARE karelik ortalama ölçüm (model). Döner: ortalama hata (nokta, 3).

    Enkoder: nicemleme + gürültü + LUT kalanı; eksen titrediği için nicemleme ortalamada kısmen silinir.
    Tespit: nokta başına SABİT ağırlık merkezi kayması (TESPIT_PX) + kare başına küçük gürültü (0,2 px).
    """
    import math as _m
    from kalibrasyon import IST, izdusum
    from gimbal_takip import ZT
    from parcalar import ENKODER
    nN = len(noktalar)
    p = np.repeat(noktalar, N_KARE, axis=0)
    adim = 2 * _m.pi / 2 ** ENKODER["bit"]
    A = np.radians(ENKODER["harmonik_derece"]) * ENKODER["lut_kalan"]
    sig = _m.radians(ENKODER["gurultu_derece"])
    d = {"p": p, "uv": [], "enc": [], "q": [], "w": []}
    for i in range(2):
        r = p - IST[i] - [0, 0, ZT]
        q0 = np.stack([np.arctan2(r[:, 1], r[:, 0]), -np.arctan2(r[:, 2], np.hypot(r[:, 0], r[:, 1]))], 1)
        q = q0 + TITREME * rng.standard_normal(q0.shape)
        faz = rng.uniform(0, 2 * _m.pi, 4)          # enkoder başına sabit (kurulum)
        h = A[0] * np.sin(q + faz[[0, 2]]) + A[1] * np.sin(2 * q + faz[[1, 3]])
        enc = np.round((q + h + sig * rng.standard_normal(q.shape)) / adim) * adim
        sapma = np.repeat(TESPIT_PX * rng.standard_normal((nN, 2)), N_KARE, axis=0)
        uv = np.column_stack(izdusum(i, q[:, 0], q[:, 1], p)) + sapma + 0.2 * rng.standard_normal((len(p), 2))
        d["q"].append(q); d["enc"].append(enc); d["uv"].append(uv); d["w"].append(np.zeros_like(q))
    e = tahmin(d, K, k) - p
    return e.reshape(nN, N_KARE, 3).mean(1)


def nokta_ozetleri(veri, kestirim):
    """Her ızgara noktası: ortalama hata vektörü, derinlik bileşeni, titreme (std), kare sayısı."""
    out = []
    for (a, b) in Izgara().pencereler():
        m = (veri["t"] >= a + YERLESME) & (veri["t"] <= b - 0.05)
        e = kestirim[m] - veri["p"][m]
        yon = veri["p"][m].mean(0) - ORTA; Z = np.linalg.norm(yon); yon /= Z
        out.append(dict(Z=Z, e=e.mean(0), derin=float(e.mean(0) @ yon), titreme=np.linalg.norm(e.std(0)),
                        n=int(m.sum())))
    return out


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(21)
    veri = ucus_verisi(("izgara",))
    tum = set(KALIBRASYON)

    # --- bağımsız model: her noktada beklenen derinlik hatası σ_i
    N_MC = 300
    noktalar = np.array(IZGARA, float)
    Kmc = kurulum(rng, N_MC, tum)
    derin_mc = []
    yon = (noktalar - ORTA) / np.linalg.norm(noktalar - ORTA, axis=1, keepdims=True)
    for k in range(N_MC):
        e = mc_ortalama(rng, Kmc, k, noktalar)
        derin_mc.append((e * yon).sum(1))
    derin_mc = np.array(derin_mc)
    # model de protokolle aynı işlemden geçer: kurulum başına ağırlıklı sabit sapma çıkarılır.
    # (kalibrasyon hatalarının büyük kısmı noktalara ortak bir kaymadır ve bu adımda düşer)
    sigma_ham = np.sqrt(np.mean(derin_mc**2, axis=0))
    w = 1 / sigma_ham**2
    kalan = derin_mc - (derin_mc @ w / w.sum())[:, None]
    sigma = np.sqrt(np.mean(kalan**2, axis=0))

    # --- simülasyon: kalibrasyon kusursuz + 200 farklı kurulum
    K0 = kurulum(rng, 1, set())
    oz0 = nokta_ozetleri(veri, tahmin(veri, K0, 0))
    N_KUR = 200
    K = kurulum(rng, N_KUR, tum)
    rms_n, aykiri, gecti, oz_hepsi = [], [], [], []
    for k in range(N_KUR):
        oz = nokta_ozetleri(veri, tahmin(veri, K, k))
        e = np.array([o["derin"] for o in oz])
        e = e - np.sum(w * e) / np.sum(w)          # protokol: ağırlıklı sabit sapma çıkarılır
        n = e / sigma
        rms_n.append(np.sqrt(np.mean(n**2))); aykiri.append(int(np.sum(np.abs(n) > 3)))
        gecti.append(BANT[0] <= rms_n[-1] <= BANT[1] and aykiri[-1] <= 1)
        oz_hepsi.append(oz)
    rms_n, aykiri, gecti = np.array(rms_n), np.array(aykiri), np.array(gecti)

    print(f"Izgara: {len(IZGARA)} nokta, nokta başına {min(o['n'] for o in oz0)}–{max(o['n'] for o in oz0)} kare")
    print(f"{'nokta':>5s} {'Z (m)':>6s} {'σ_i model':>10s} | kalibrasyon kusursuz: {'ort. hata':>9s} {'derinlik':>8s} {'titreme':>8s}")
    for i, (o, s) in enumerate(zip(oz0, sigma)):
        print(f"{i + 1:5d} {o['Z']:6.2f} {1000 * s:8.1f} mm | {1000 * np.linalg.norm(o['e']):20.1f} mm "
              f"{1000 * o['derin']:+7.1f} {1000 * o['titreme']:7.1f}")
    ort_hata0 = np.sqrt(np.mean([np.sum(o["e"] ** 2) for o in oz0]))
    ort_hata = [np.sqrt(np.mean([np.sum(o["e"] ** 2) for o in oz])) for oz in oz_hepsi]
    print(f"\nNoktaların ortalama hatasının RMS'i (protokoldeki asıl grafik):")
    print(f"  kalibrasyon kusursuz: {1000 * ort_hata0:.1f} mm | kurulumlarla ortanca {1000 * np.median(ort_hata):.1f} mm, "
          f"%90'ı {1000 * np.percentile(ort_hata, 90):.1f} mm altında")
    print(f"  bir noktadaki kare titremesi ortalama {1000 * np.mean([o['titreme'] for o in oz0]):.1f} mm "
          f"(başarı ölçütüne girmez, teşhis içindir)")
    print(f"\nBaşarı ölçütü, 200 kurulum: RMS(n_i) ortanca {np.median(rms_n):.2f} "
          f"(%10–90: {np.percentile(rms_n, 10):.2f}–{np.percentile(rms_n, 90):.2f}), bant {BANT[0]}–{BANT[1]}")
    print(f"  |n_i|>3 olan nokta: ortalama {aykiri.mean():.2f} | iki ölçüt birden geçti: %{100 * gecti.mean():.0f} kurulum")

    # --- grafik
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.2))
    Z = np.array([o["Z"] for o in oz0])
    ax[0].plot(Z, 1000 * sigma, "k_", ms=18, mew=2, label="model σ_i (AS5600 + kalibrasyon + tespit)")
    ax[0].plot(Z, 1000 * np.abs([o["derin"] for o in oz0]), "o", color="C0", label="|derinlik hatası|, kalibrasyon kusursuz")
    ornek = [oz_hepsi[k] for k in np.argsort(ort_hata)[[N_KUR // 2, int(0.9 * N_KUR)]]]
    for oz, renk, et in zip(ornek, ("C1", "C3"), ("ortanca kurulum", "%90'lık kurulum")):
        ax[0].plot(Z, 1000 * np.abs([o["derin"] for o in oz]), "s", color=renk, alpha=0.8, label=f"|derinlik hatası|, {et}")
    ax[0].set(xlabel="bazın ortasından uzaklık Z (m)", ylabel="noktanın ortalama derinlik hatası (mm)",
              title="13 noktalı ızgara: noktaların ortalama hatası")
    ax[0].grid(alpha=0.3); ax[0].legend(fontsize=8)
    ax[1].hist(rms_n, bins=30, color="C0", alpha=0.8)
    for x in BANT:
        ax[1].axvline(x, color="C3", ls="--")
    ax[1].set(xlabel="RMS(n_i)", ylabel="kurulum sayısı",
              title=f"Başarı ölçütü, 200 kurulum (geçti %{100 * gecti.mean():.0f})")
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(KAYIT / "basari_olcutu.png", dpi=115)
