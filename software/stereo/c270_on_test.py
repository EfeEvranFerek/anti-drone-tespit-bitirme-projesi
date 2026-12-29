"""BEY-STAR · C270 ön testi (malzeme almadan önce, ~10 dakika).

Cevapladığı sorular:
  1. Otomatik pozlama OpenCV'den kapanıyor mu?  (Okunan değere değil, görüntünün
     parlaklığına bakılır: elle pozlama gerçekten çalışıyorsa her adımda parlaklık ~yarıya iner.)
  2. Pozlama en fazla ne kadar kısalıyor, kare hızı (fps) buna dayanıyor mu?
  3. İki kamera aynı anda 60 s kayıtta: zaman damgası jitter'ı, geç gelen ve düşen kare oranı,
     iki kameranın saat farkı (ppm). Deney protokolü Aşama 4'teki sanal deney varsayımlarıyla
     (2 ms jitter, karelerin %5'i ~10 ms geç, %1 düşen kare) karşılaştırılır.

Kurulum:
  pip install opencv-python numpy matplotlib

Kullanım (iki C270 dizüstüne doğrudan takılı, hub yok):
  python c270_on_test.py                      # her şey: pozlama taraması + 60 s zaman kaydı
  python c270_on_test.py --sadece pozlama
  python c270_on_test.py --sadece zaman --pozlama -9
  python c270_on_test.py --analiz sonuc_klasoru/zaman_damgalari.csv   # kayıtlı veriyi yeniden analiz et

Pozlama testinde kamerayı düz, sabit, iyi aydınlatılmış bir sahneye (duvar, masa) çevirin ve
oynatmayın. Titreşen (ucuz LED, floresan) lamba kısa pozlamada parlaklığı zıplatır; mümkünse
pencere ışığı ya da titreşimsiz LED kullanın.

DirectShow'da CAP_PROP_EXPOSURE değeri log2(saniye)'dir: -5 ≈ 31 ms, -7 ≈ 7,8 ms, -9 ≈ 1,95 ms,
-10 ≈ 0,98 ms. MSMF'de birim sürücüye göre değişir; ham değer raporlanır.
"""
import argparse
import csv
import os
import sys
import threading
import time
from datetime import datetime

import numpy as np

# MSMF donanım dönüşümleri açıkken kamera açılışı dakikalarca takılabiliyor (ilk denemede oldu);
# kapalıyken 0,2 s'de açıldı. cv2 içe aktarılmadan önce ayarlanmalı.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

POZLAMA_DEGERLERI = list(range(-1, -14, -1))   # DirectShow: 2^-1 s ... 2^-13 s
GENISLIK, YUKSEKLIK, FPS = 1280, 720, 30

# Protokol Aşama 4'teki sanal deney varsayımları (karşılaştırma için). Sanal deneyde karelerin %5'i
# ortalaması 10 ms olan üstel ek gecikme alıyordu; bunların 10 ms'yi aşanı %5 · e^-1 ≈ %1,8.
VARSAYIM_JITTER_MS = 2.0
VARSAYIM_GEC_ORANI = 0.05 * np.exp(-1)
VARSAYIM_DUSME_ORANI = 0.01


# --------------------------------------------------------------------------- kamera

def backend_kodu(cv2, ad):
    return {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF}[ad]


def kamera_ac(cv2, indeks, backend):
    cap = cv2.VideoCapture(indeks, backend_kodu(cv2, backend))
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, GENISLIK)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, YUKSEKLIK)
    cap.set(cv2.CAP_PROP_FPS, FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)        # her backend desteklemez; zararı yok
    return cap


def fourcc_str(cv2, cap):
    v = int(cap.get(cv2.CAP_PROP_FOURCC))
    return "".join(chr((v >> 8 * i) & 0xFF) for i in range(4)).strip("\x00") or "?"


def ayarlari_oku(cv2, cap):
    p = cv2
    return {
        "fourcc": fourcc_str(cv2, cap),
        "genislik": cap.get(p.CAP_PROP_FRAME_WIDTH),
        "yukseklik": cap.get(p.CAP_PROP_FRAME_HEIGHT),
        "fps_ayar": cap.get(p.CAP_PROP_FPS),
        "oto_pozlama": cap.get(p.CAP_PROP_AUTO_EXPOSURE),
        "pozlama": cap.get(p.CAP_PROP_EXPOSURE),
        "kazanc": cap.get(p.CAP_PROP_GAIN),
        "oto_beyaz": cap.get(p.CAP_PROP_AUTO_WB),
    }


def olc(cv2, cap, sure):
    """`sure` saniye kare oku: ortalama parlaklık, doymuş piksel oranı, fps."""
    parl, doy, n = [], [], 0
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < sure:
        ok, kare = cap.read()
        if not ok:
            continue
        n += 1
        gri = cv2.cvtColor(kare[::8, ::8], cv2.COLOR_BGR2GRAY)
        parl.append(gri.mean())
        doy.append((gri > 250).mean())
    dt = time.perf_counter() - t0
    if n == 0:
        return float("nan"), float("nan"), 0.0, float("nan")
    p = np.array(parl)
    return p.mean(), float(np.mean(doy)), n / dt, p.std() / max(p.mean(), 1e-6)


def elle_pozlamaya_gec(cv2, cap, backend):
    """Sürücüye göre değişen 'elle' değerlerini sırayla dener; okunan değeri döndürür.
    Asıl karar parlaklık taramasından verilir, buradaki okuma sadece bilgi içindir."""
    adaylar = [0.25, 1, 0] if backend == "dshow" else [1, 0.25, 0]
    sonuc = []
    for a in adaylar:
        kabul = cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, a)
        sonuc.append((a, kabul, cap.get(cv2.CAP_PROP_AUTO_EXPOSURE)))
        if kabul:
            break
    cap.set(cv2.CAP_PROP_AUTO_WB, 0)
    return sonuc


def pozlama_testi(cv2, indeks, backend, rapor):
    rapor.append(f"\n=== Pozlama testi · kamera {indeks} · {backend} ===")
    cap = kamera_ac(cv2, indeks, backend)
    if cap is None:
        rapor.append("Kamera açılamadı.")
        return None
    olc(cv2, cap, 2.0)                                     # ısınma
    bas = ayarlari_oku(cv2, cap)
    rapor.append(f"Açılış ayarları: {bas}")
    oto_parl, _, oto_fps, _ = olc(cv2, cap, 2.0)
    rapor.append(f"Otomatik pozlamada: parlaklık {oto_parl:.1f}, fps {oto_fps:.1f}")
    # MSMF fourcc'yi anlamsız bir kodla döndürür; asıl ölçüt 1280x720'de 30 fps alınıp alınmadığı.
    if oto_fps < 25 or int(bas["genislik"]) != GENISLIK:
        rapor.append(f"UYARI: 1280x720'de 30 fps alınamadı (format {bas['fourcc']!r}, {oto_fps:.1f} fps). "
                     "C270'de bu genelde sıkıştırmasız YUY2 demektir; USB 2.0'da 720p'yi ~7,5 fps'e sınırlar.")

    denemeler = elle_pozlamaya_gec(cv2, cap, backend)
    rapor.append("Otomatik pozlamayı kapatma denemeleri (yazılan, kabul, geri okunan): "
                 + ", ".join(f"({a}, {k}, {g})" for a, k, g in denemeler))

    satirlar = []
    for v in POZLAMA_DEGERLERI:
        kabul = cap.set(cv2.CAP_PROP_EXPOSURE, v)
        olc(cv2, cap, 0.7)                                 # yeni ayarın oturmasını bekle
        parl, doy, fps, titresim = olc(cv2, cap, 1.5)
        satirlar.append(dict(deger=v, kabul=kabul, okunan=cap.get(cv2.CAP_PROP_EXPOSURE),
                             ms=1000 * 2.0 ** v if backend == "dshow" else float("nan"),
                             parlaklik=parl, doymus=doy, fps=fps, titresim=titresim))
        rapor.append(f"  pozlama {v:>3}: kabul={kabul!s:5} okunan={satirlar[-1]['okunan']:>7.2f} "
                     f"~{satirlar[-1]['ms']:7.2f} ms  parlaklık {parl:6.1f}  doymuş %{100*doy:4.1f}  "
                     f"fps {fps:5.1f}  kareler arası parlaklık oynaması %{100*titresim:4.1f}")

    # Otomatik pozlamaya geri dön (sürücü ayarı kalıcı olabilir)
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, bas["oto_pozlama"])
    cap.release()
    return satirlar


def pozlama_karari(satirlar, backend, rapor):
    """Parlaklık adım adım yarıya iniyorsa elle pozlama çalışıyor demektir."""
    p = np.array([s["parlaklik"] for s in satirlar])
    d = np.array([s["doymus"] for s in satirlar])
    v = np.array([s["deger"] for s in satirlar])
    gecerli = (d < 0.02) & (p > 3)                     # doymamış ve tamamen kararmamış adımlar
    oranlar = p[:-1] / np.maximum(p[1:], 1e-6)
    oranlar = oranlar[gecerli[:-1] & gecerli[1:]]
    karar = {}
    if np.nanmax(p) / max(np.nanmin(p), 1e-6) < 1.5:
        rapor.append("SONUÇ: Parlaklık pozlama değeriyle değişmiyor -> otomatik pozlama KAPANMADI "
                     "(ya da değer yok sayılıyor). Diğer backend'i ya da --ayar-penceresi'ni deneyin.")
        karar["elle_calisiyor"] = False
        return karar
    karar["elle_calisiyor"] = True
    rapor.append(f"SONUÇ: Elle pozlama çalışıyor. Doymamış adımlarda ardışık parlaklık oranı medyanı "
                 f"{np.median(oranlar) if oranlar.size else float('nan'):.2f} (ışık yarıya inince gamma kodlu "
                 f"piksel değeri ~1,37 kat düşer; 1,3–2,0 arası beklenir).")
    # En kısa etkili pozlama: parlaklığın hâlâ düştüğü son adım
    en_kisa = v[0]
    for i in range(1, len(v)):
        if p[i] < 0.8 * p[i - 1] and p[i] > 1:
            en_kisa = v[i]
    karar["en_kisa"] = int(en_kisa)
    ms = 1000 * 2.0 ** en_kisa if backend == "dshow" else float("nan")
    fps_en_kisa = [s["fps"] for s in satirlar if s["deger"] == en_kisa][0]
    rapor.append(f"En kısa etkili pozlama: {en_kisa}" + (f" (~{ms:.2f} ms)" if backend == "dshow" else "")
                 + f", bu pozlamada fps {fps_en_kisa:.1f}.")
    hedef = [s for s in satirlar if s["deger"] in (-9, -10)]
    for s in hedef:
        rapor.append(f"  Sarkaç için aday {s['deger']} (~{s['ms']:.2f} ms): parlaklık {s['parlaklik']:.1f}, "
                     f"fps {s['fps']:.1f}" + ("  <- çok karanlık, güçlü ışık gerekir" if s['parlaklik'] < 20 else ""))
    yavas = [s for s in satirlar if s["fps"] < 28 and s["deger"] <= -6]
    if yavas:
        rapor.append("UYARI: kısa pozlamada bile fps 28'in altına düşen adımlar var: "
                     + ", ".join(str(s["deger"]) for s in yavas))
    return karar


# --------------------------------------------------------------------------- zaman kaydı

def zaman_kaydi(cv2, kameralar, backend, pozlama, sure, klasor, rapor):
    rapor.append(f"\n=== Zaman damgası kaydı · kameralar {kameralar} · {backend} · {sure} s ===")
    caps = []
    for k in kameralar:
        cap = kamera_ac(cv2, k, backend)
        if cap is None:
            rapor.append(f"Kamera {k} açılamadı.")
            for c in caps:
                c.release()
            return None
        if pozlama is not None:
            elle_pozlamaya_gec(cv2, cap, backend)
            cap.set(cv2.CAP_PROP_EXPOSURE, pozlama)
        caps.append(cap)
    for k, cap in zip(kameralar, caps):
        rapor.append(f"Kamera {k} ayarları: {ayarlari_oku(cv2, cap)}")
        ok, kare = cap.read()
        if ok:
            cv2.imwrite(os.path.join(klasor, f"kamera_{k}.jpg"), kare)   # L/R kimliği için

    kayitlar = {k: [] for k in kameralar}
    engel = threading.Barrier(len(caps) + 1)
    durdur = threading.Event()

    def oku(k, cap):
        for _ in range(60):                      # ~2 s ısınma
            cap.read()
        engel.wait()
        i = 0
        while not durdur.is_set():
            ok = cap.grab()
            t = time.perf_counter()              # kare geldiği an
            pos = cap.get(cv2.CAP_PROP_POS_MSEC)
            if ok:
                cap.retrieve()                    # gerçek deneydeki gibi çözme maliyeti de olsun
            kayitlar[k].append((i, t, pos, int(ok)))
            i += 1

    th = [threading.Thread(target=oku, args=(k, c), daemon=True) for k, c in zip(kameralar, caps)]
    for t in th:
        t.start()
    engel.wait()
    print(f"Kayıt başladı ({sure} s), kameralara dokunmayın...")
    time.sleep(sure)
    durdur.set()
    for t in th:
        t.join(timeout=5)
    for c in caps:
        c.release()

    yol = os.path.join(klasor, "zaman_damgalari.csv")
    with open(yol, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["kamera", "kare", "t_perf_s", "pos_msec", "ok"])
        for k in kameralar:
            for i, t, pos, ok in kayitlar[k]:
                w.writerow([k, i, f"{t:.6f}", f"{pos:.3f}", ok])
    rapor.append(f"Kayıt: {yol}")
    return yol


# --------------------------------------------------------------------------- analiz

def duzgun_zaman(stamp, esik=0.008, pencere=30):
    """Protokol Aşama 4, adım 1 (PLL): her kare son `pencere` iyi karenin doğrusuna göre
    numaralanır, sonra bütün kayıt tek doğruya fit edilir. Dönen: fit zamanı (şüpheli kare NaN),
    artıklar, periyot."""
    a = np.median(np.diff(stamp))
    k = np.zeros(stamp.size)
    iyi = np.zeros(stamp.size, bool)
    iyi[0] = True
    gk, gs = [0.0], [stamp[0]]
    for i in range(1, stamp.size):
        b_yerel = np.median(np.array(gs[-pencere:]) - a * np.array(gk[-pencere:]))
        ki = np.round((stamp[i] - b_yerel) / a)
        k[i] = ki
        if ki > gk[-1] and abs(stamp[i] - (a * ki + b_yerel)) < esik:
            iyi[i] = True
            gk.append(ki)
            gs.append(stamp[i])
    a, b = np.polyfit(k[iyi], stamp[iyi], 1)
    r = stamp - (a * k + b)
    iyi &= np.abs(r) < esik
    a, b = np.polyfit(k[iyi], stamp[iyi], 1)
    r = stamp - (a * k + b)
    g = a * k + b
    g[~iyi] = np.nan
    return g, r, a, k


def analiz(csv_yolu, klasor, rapor):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    veri = {}
    with open(csv_yolu, encoding="utf-8") as f:
        for s in csv.DictReader(f):
            if int(s["ok"]):
                veri.setdefault(s["kamera"], []).append((float(s["t_perf_s"]), float(s["pos_msec"])))
    rapor.append(f"\n=== Analiz · {csv_yolu} ===")
    ozet = {}
    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    renk = ["tab:blue", "tab:orange", "tab:green", "tab:red"]
    for j, (k, rows) in enumerate(sorted(veri.items())):
        t = np.array([r[0] for r in rows])
        pos = np.array([r[1] for r in rows])
        if t.size < 50:
            rapor.append(f"Kamera {k}: yalnızca {t.size} kare, analiz atlandı.")
            continue
        d = np.diff(t) * 1000
        per = np.median(d)
        # MSMF'de POS_MSEC kameranın kendi kare zamanı: kare başına tam 33,33 ms artar, düşen kareleri
        # sayar (0,5 s beklemede 13 kare atladı). Varsa kare numarası ondan gelir; PLL yalnızca yedek.
        pos_var = np.isfinite(pos).all() and np.ptp(pos) > 0 and bool(np.all(np.diff(pos) > 0))
        if pos_var:
            dp = np.diff(pos)
            kno = np.concatenate([[0], np.cumsum(np.round(dp / np.median(dp)))])
            a, b = np.polyfit(kno, t, 1)               # gecikmeler bağımsız -> eğim yansız
            r_ms = (t - (a * kno + b)) * 1000
            iyi = np.ones(t.size, bool)
            kaynak = "CAP_PROP_POS_MSEC (kameranın kare zamanı)"
        else:
            g, r, a, kno = duzgun_zaman(t)
            r_ms = r * 1000
            iyi = ~np.isnan(g)
            kaynak = "PLL (perf_counter damgalarından)"
        r_ms -= np.percentile(r_ms[iyi], 1)            # alt zarf = en erken gelen kare, gecikme >= 0
        beklenen = int(kno[-1]) + 1
        dusen = max(0, beklenen - t.size)
        gec = np.mean((r_ms > 10) | ~iyi)
        y = np.percentile(r_ms[iyi], [50, 90, 99])
        ozet[k] = dict(t=t, a=a, per=per)
        rapor.append(
            f"Kamera {k}: {t.size} kare, ortalama fps {(t.size - 1) / (t[-1] - t[0]):.2f}; kare numarası: {kaynak}\n"
            f"  ardışık perf_counter farkı: medyan {per:.2f} ms, std {np.std(d):.2f} ms (min {d.min():.1f}, max {d.max():.1f})\n"
            f"  kameradan sonra bilgisayara varış gecikmesi (değişen kısım): medyan {y[0]:.1f}, %90 {y[1]:.1f}, "
            f"%99 {y[2]:.1f} ms, std {np.std(r_ms[iyi]):.2f} ms  [sanal deney: std {VARSAYIM_JITTER_MS} ms]\n"
            f"  10 ms'den geç gelen kare %{100 * gec:.1f}  [sanal deney %{100 * VARSAYIM_GEC_ORANI:.1f}]\n"
            f"  düşen kare {dusen} = %{100 * dusen / beklenen:.2f}  [sanal deney %{100 * VARSAYIM_DUSME_ORANI:.0f}]\n"
            f"  kamera saati, bilgisayar saatine göre {(a * 30 - 1) * 1e6:+.0f} ppm (60 s'lik kayıtta ±~10 ppm belirsiz)"
            + ("" if pos_var else f"\n  PLL'nin attığı kare %{100 * (1 - iyi.mean()):.1f}"))
        if not pos_var:
            rapor.append("  CAP_PROP_POS_MSEC kullanılamıyor (sabit, sıfır ya da monoton değil).")

        tt = t - t[0]
        ax[0, 0].plot(tt[1:], d, ".", ms=2, color=renk[j % 4], label=f"kamera {k}")
        ax[0, 1].hist(d, bins=np.arange(0, max(80, d.max() + 2), 1), alpha=0.6, color=renk[j % 4],
                      label=f"kamera {k}")
        ax[1, 0].plot(tt, r_ms, ".", ms=2, color=renk[j % 4], label=f"kamera {k}")
        ax[1, 1].hist(r_ms[iyi], bins=np.arange(-2, max(30, np.nanmax(r_ms) + 2), 1), alpha=0.6,
                      color=renk[j % 4], label=f"kamera {k}")

    if len(ozet) >= 2:
        k1, k2 = sorted(ozet)[:2]
        ppm = (ozet[k1]["a"] / ozet[k2]["a"] - 1) * 1e6
        rapor.append(f"Kamera {k1} ve {k2} saat farkı: {ppm:+.0f} ppm "
                     f"(10 dk'da {abs(ppm) * 1e-6 * 600 * 1000:.0f} ms kayma; damga fiti bunu izler)")

    ax[0, 0].set(title="Ardışık kare farkı", xlabel="zaman (s)", ylabel="ms")
    ax[0, 1].set(title="Ardışık kare farkı dağılımı", xlabel="ms", ylabel="kare sayısı")
    ax[1, 0].set(title="Varış gecikmesi (kare numarası doğrusuna göre)", xlabel="zaman (s)", ylabel="ms")
    ax[1, 0].axhline(10, color="gray", ls="--", lw=0.8)
    ax[1, 1].set(title="Varış gecikmesi dağılımı", xlabel="ms", ylabel="kare sayısı")
    for a_ in ax.flat:
        a_.grid(alpha=0.3)
        if a_.get_legend_handles_labels()[0]:
            a_.legend()
    fig.tight_layout()
    png = os.path.join(klasor, "jitter.png")
    fig.savefig(png, dpi=120)
    rapor.append(f"Grafik: {png}")


# --------------------------------------------------------------------------- ana akış

def main():
    ap = argparse.ArgumentParser(description="BEY-STAR C270 ön testi")
    ap.add_argument("--kameralar", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--backend", choices=["dshow", "msmf"], default="msmf",
                    help="zaman kaydında kullanılacak backend (ilk denemede DirectShow MJPG'yi kabul "
                         "etmedi ve 720p'de 7,5 fps verdi; MSMF 30 fps verdi)")
    ap.add_argument("--sure", type=float, default=60.0, help="zaman kaydı süresi (s)")
    ap.add_argument("--pozlama", default="oto-sec",
                    help="zaman kaydındaki pozlama: sayı (ör. -9), 'otomatik' ya da 'oto-sec' "
                         "(pozlama testinden ~2 ms'ye en yakın çalışan değer)")
    ap.add_argument("--sadece", choices=["pozlama", "zaman"])
    ap.add_argument("--ayar-penceresi", action="store_true",
                    help="DirectShow sürücü ayar penceresini açar (OpenCV'den kapanmazsa elle denemek için)")
    ap.add_argument("--analiz", help="var olan zaman_damgalari.csv'yi yeniden analiz et")
    args = ap.parse_args()

    klasor = os.path.join(os.getcwd(), "c270_test_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(klasor, exist_ok=True)
    rapor = [f"BEY-STAR C270 ön testi · {datetime.now():%Y-%m-%d %H:%M}"]

    try:
        if args.analiz:
            analiz(args.analiz, klasor, rapor)
            return
        try:
            import cv2
        except ImportError:
            rapor.append("OpenCV kurulu değil: pip install opencv-python numpy matplotlib")
            return
        rapor.append(f"OpenCV {cv2.__version__}")

        if args.ayar_penceresi:
            cap = kamera_ac(cv2, args.kameralar[0], "dshow")
            cap.set(cv2.CAP_PROP_SETTINGS, 1)
            input("Sürücü ayar penceresi açıldı. Pozlamayı elle ayarlayın, Enter'a basın...")
            rapor.append(f"Pencere sonrası ayarlar: {ayarlari_oku(cv2, cap)}")
            cap.release()

        karar = {}
        if args.sadece != "zaman":
            for backend in ("dshow", "msmf"):
                for k in args.kameralar:
                    satirlar = pozlama_testi(cv2, k, backend, rapor)
                    if satirlar:
                        with open(os.path.join(klasor, f"pozlama_{backend}_kamera{k}.csv"), "w",
                                  newline="", encoding="utf-8") as f:
                            w = csv.DictWriter(f, fieldnames=list(satirlar[0]))
                            w.writeheader()
                            w.writerows(satirlar)
                        kr = pozlama_karari(satirlar, backend, rapor)
                        if backend == args.backend and k == args.kameralar[0]:
                            karar = kr
                    print("\n".join(rapor[-4:]))

        if args.sadece != "pozlama":
            if args.pozlama == "otomatik":
                poz = None
            elif args.pozlama == "oto-sec":
                if karar.get("elle_calisiyor") and args.backend == "dshow":
                    poz = max(-9, karar["en_kisa"])          # ~2 ms ya da donanımın izin verdiği en kısa
                elif karar.get("elle_calisiyor"):
                    poz = -7                                 # MSMF: birim belirsiz; kare süresinin altında kalsın
                elif karar.get("elle_calisiyor") is False:
                    poz = None
                    rapor.append("Elle pozlama çalışmadığı için zaman kaydı otomatik pozlamada yapıldı.")
                else:
                    poz = -9 if args.backend == "dshow" else None
            else:
                poz = float(args.pozlama)
            rapor.append(f"Zaman kaydı pozlaması: {poz if poz is not None else 'otomatik'}")
            yol = zaman_kaydi(cv2, args.kameralar, args.backend, poz, args.sure, klasor, rapor)
            if yol:
                analiz(yol, klasor, rapor)
    finally:
        metin = "\n".join(rapor)
        with open(os.path.join(klasor, "rapor.txt"), "w", encoding="utf-8") as f:
            f.write(metin + "\n")
        print("\n" + metin)
        print(f"\nTüm çıktılar: {klasor}")


if __name__ == "__main__":
    main()
