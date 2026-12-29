"""Yanlış alarm kuralını seçer: güven eşiği + zaman penceresi YALNIZ doğrulama setinde seçilir, test bir kez ölçülür.
Seçim ölçütü (önceden yazıldı): doğrulamanın drone'suz videolarında 0 alarm; bunu sağlayanlardan, doğrulamada >= 64 px
drone'lu karelerde alarmı en çok açık tutan. Pencere saniye cinsinden (kaynakların fps'i farklı). --test verilmezse teste bakılmaz."""
import sys, numpy as np, degerlendir as D
D.VERI = D.os.path.join(D.KOK, "yolo_v3"); D.ONBELLEK = D.os.path.join(D.KOK, "degerlendirme_v3")
def hazir(kume):
    out = []
    for (k, v), s in D.videolar(D.yukle(kume)[1]).items():
        if not D.FPS.get(k): continue                       # fps bilinmiyor (mav) ya da tek resim
        no = [x["kare"] for x in s]; adim = float(np.median(np.diff(no))) if len(no) > 1 else 1.
        out.append(dict(k=k, v=v, dt=adim / D.FPS[k], neg=k in D.NEG, c=np.array([x["conf"].max() if len(x["conf"]) else 0 for x in s]),
                        g=np.array([x["gt_conf"].max() if len(x["gt_conf"]) else 0 for x in s]), b=np.array([x["boy"].max() if len(x["boy"]) else 0 for x in s])))
    return out
def pencere(v, T, oran):
    if T == 0: return 5, 3
    n = max(1, round(T / v["dt"])); return n, max(1, int(np.ceil(oran * n)))
def olc(V, e, T, oran):
    al = []; dk = []; t = {0: [0, 0], 64: [0, 0]}; tur = {}
    for v in V:
        n, m = pencere(v, T, oran)
        if v["neg"]:
            a = D.kural(v["c"] >= e, n, m); o = int(a[0]) + int((a[1:] & ~a[:-1]).sum()); al.append(o); dk.append(len(a) * v["dt"] / 60)
            q = "aot" if v["k"] == "aot" else next((x for x in ("AIRPLANE", "BIRD", "HELICOPTER") if x in v["v"].upper()), "?"); tur[q] = tur.get(q, 0) + o
        else:
            a = D.kural(v["g"] >= e, n, m)
            for s in t: i = v["b"] > s if s == 0 else v["b"] >= s; t[s][0] += int((a & i).sum()); t[s][1] += int(i.sum())
    return np.array(al), np.array(dk), {s: x[0] / max(x[1], 1) for s, x in t.items()}, tur
if __name__ == "__main__":
    if "--test" in sys.argv: T, o, e = 3, .8, .5          # doğrulamada seçildi (testsiz çalıştırma bunu yeniden bulur)
    else:
        val = hazir("val"); R = []
        for T, oran in [(0, .6)] + [(T, o) for T in (.5, 1, 2, 3) for o in (.6, .8)]:
            for e in np.arange(.2, .951, .01):
                a, dk, r, _ = olc(val, e, T, oran)
                if a.sum() == 0: R.append((r[64], r[0], T, oran, round(float(e), 2))); break
        print("doğrulama drone'suz süre %.1f dk, video %d" % (dk.sum(), len(dk)))
        for x in sorted(R, reverse=True): print("  >=64px %.3f hepsi %.3f | T %.1f s oran %.1f eşik %.2f" % x)
        _, _, T, o, e = max(R)
        print("SEÇİLEN", T, o, e)
    if "--test" in sys.argv:
        from concurrent.futures import ProcessPoolExecutor as H
        with H(2) as h: V = sum(h.map(hazir, ("test", "fa_test")), []); g = np.random.default_rng(0)
        for ad, p in (("eski (0,33; 5'in 3'ü)", (.33, 0, .6)), ("seçilen", (e, T, o))):
            a, dk, r, tur = olc(V, *p); i = g.integers(0, len(a), (4000, len(a))); y = a[i].sum(1) / dk[i].sum(1)
            print(f"TEST {ad}: {a.sum()} alarm / {dk.sum():.1f} dk = {a.sum() / dk.sum():.2f}/dk (%95 {np.percentile(y, 2.5):.2f}-{np.percentile(y, 97.5):.2f}), kural sonrası >=64px {100 * r[64]:.1f} %, hepsi {100 * r[0]:.1f} %, {tur}")
