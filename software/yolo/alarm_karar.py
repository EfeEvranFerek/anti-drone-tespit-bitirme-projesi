"""Alarm mantığı adayları (v3 tahminleri). P: pencere (son T s'nin oran'ında güven >= e). K: kanıt biriktirme
(S += dt*(güven - k), S >= h olunca aç). '+U': zor aç, kolay kapatma (1 s boyunca hiç >= 0,33 görülmezse kapat).
Eşik (e ya da h) her adayda doğrulamanın drone'suz videolarında alarm sayısını `izin` altında tutan en düşük değer."""
import numpy as np
TAKIP = .33
def acik(c, dt, r):
    tur, a, b, e, u = r
    if tur == "P":
        n = max(1, round(a / dt)); m = max(1, int(np.ceil(b * n - 1e-9))); o = np.convolve(c >= e, np.ones(n, int))[:len(c)] >= m
    else:
        o = np.zeros(len(c), bool); s = 0.
        for i, x in enumerate(c): s = min(max(0., s + dt * (x - a)), 2 * e); o[i] = s >= e
    if not u: return o
    n = max(1, int(np.ceil(1 / dt - 1e-9))); gor = np.convolve(c >= TAKIP, np.ones(n, int))[:len(c)] > 0
    y = np.zeros(len(c), bool); d = False
    for i in range(len(c)): d = o[i] or (d and gor[i]); y[i] = d
    return y
def olc(V, r):
    al = dk = 0; f = {0: [0, 0], 64: [0, 0]}; gec = []; ala = []
    for v in V:
        if v["neg"]:
            a = acik(v["c"], v["dt"], r); al += int(a[0]) + int((a[1:] & ~a[:-1]).sum()); dk += len(a) * v["dt"] / 60; ala.append(int(a[0]) + int((a[1:] & ~a[:-1]).sum()))
        else:
            a = acik(v["g"], v["dt"], r); g = v["b"] > 0
            for s in f: i = g & (v["b"] >= s); f[s][0] += int((a & i).sum()) * v["dt"]; f[s][1] += int(i.sum()) * v["dt"]
            if (v["b"] >= 64).mean() > .5: t0 = np.argmax(g); w = np.flatnonzero(a); gec.append((w[0] - t0 + 1) * v["dt"] if len(w) else np.inf)
    gec = np.array(gec); return dict(dk=dk, al=al, liste=ala, b64=f[64][0] / f[64][1], hep=f[0][0] / f[0][1], vid=np.isfinite(gec).mean(), n=len(gec), gec=np.median(gec), gec90=np.percentile(gec, 90, method="lower"))
def ayarla(V, tur, a, b, u, izin=0):
    neg = [v for v in V if v["neg"]]
    for e in (np.arange(.2, .96, .01) if tur == "P" else np.arange(.05, 4, .05)):
        if olc2(neg, (tur, a, b, e, u)) <= izin: return (tur, a, b, round(float(e), 2), u)
def olc2(neg, r):
    t = 0
    for v in neg: a = acik(v["c"], v["dt"], r); t += int(a[0]) + int((a[1:] & ~a[:-1]).sum())
    return t
def adaylar(V, izin=0):
    L = [("P", T, o) for T in (.5, 1, 2, 3, 4) for o in (.6, .8)] + [("K", k, 0) for k in (.2, .3, .4, .5, .6)]
    return [r for t, a, b in L for u in (0, 1) if (r := ayarla(V, t, a, b, u, izin))]
if __name__ == "__main__":      # python alarm_karar.py  (etiketler tek tek okunur: ~5 dk)
    from alarm_kurali import hazir
    V = hazir("val"); R = sorted(adaylar(V), key=lambda r: -olc(V, r)["b64"])
    for r in R: print(r, {k: x for k, x in olc(V, r).items() if k != "liste"})
    print("SEÇİLEN", R[0], "\nTEST", {k: x for k, x in olc(hazir("test") + hazir("fa_test"), R[0]).items() if k != "liste"})
