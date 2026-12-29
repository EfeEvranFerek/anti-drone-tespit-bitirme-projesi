"""A deneyi (25 Aralık 2026) - bağımsız ikinci analiz (Berkay Dal). Kayıtları yalnız okur.
Kurallar veriye bakılıp değiştirilmedi, protokolden: e = kamera - (lazer + 33,5 mm), EĞİK mesafede;
baz başına ağırlıklı sapma çıkarılır; n = (e - sapma)/sqrt(sigma_i^2 + sref^2), sigma_i = 0,5 px/koordinat, Jacobian ile;
bant = 20.000 sanal deneyde RMS(n)'nin %2,5-%97,5'i (sref kendi belirsizliğiyle); ikinci ölçüt: |n|>3 en çok bir nokta.
İlk ölçümler kullanılır (1 m P12 ve 0,25 m P11: lazeri olan tekrar 2). Kontrol tekrarları girmez."""
import csv, os, sys
import numpy as np
from scipy.optimize import minimize_scalar
B = os.path.dirname(os.path.abspath(__file__)); K = os.path.join(B, ".."); sys.path.insert(0, os.path.join(B, "..", "..", "..", "software", "stereo"))
sys.dont_write_bytecode = True
from olcum import Stereo
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
P = ("P1", "P2", "P3", "P4", "P5", "P6", "P9", "P11", "P12"); SD = .5; YARICAP = 33.5
oku = lambda y: list(csv.DictReader(open(os.path.join(K, y), encoding="utf-8")))

def veri():
    tab = {(float(x["baz_m"]), x["nokta"]): 1000 * float(x["lazer_m"]) for x in oku("nokta_tablosu_9.csv") if x["lazer_m"]}
    out = []
    for b, k, ozel in ((1., "B100", {"P12": "2"}), (.25, "B025", {"P11": "2"})):
        S = Stereo(os.path.join(K, "stereo_" + k)); g = {}
        for x in oku(f"olcum_{k}/olcum.csv"):
            if x["mesafe_m"]: g.setdefault((x["nokta"], x["tekrar"]), []).append([float(x[c]) for c in ("uL_A", "vL_A", "uR_A", "vR_A", "mesafe_m")])
        for p in P:
            a = np.array(g[p, ozel.get(p, "1")]); u = a[:, :4].mean(0); h = .01
            J = np.array([(S.ucgenle(*(u + h * d))[1] - S.ucgenle(*(u - h * d))[1]) / (2 * h) * 1000 for d in np.eye(4)])
            m = 1000 * a[:, 4].mean(); z = 1000 * S.ucgenle(*u)[0][2]
            out.append(dict(baz=b, nokta=p, mesafe=m, e=m - tab[b, p] - YARICAP, k=np.linalg.norm(J), basit=z * z * 2 ** .5 / (S.f * 1000 * S.baz_m), titreme=1000 * a[:, 4].std(ddof=1), disp=m * m / (S.f * 1000 * S.baz_m), n_kare=len(a)))
        if b == 1:
            q = {x["tekrar"]: 1000 * float(x["lazer_m"]) for x in oku("p1_lazer.csv")}
            p1 = [1000 * np.mean([r[4] for r in g["P1", t]]) - q[t] - YARICAP for t in q]
    return out, np.array(p1)

def coz(e, k, baz, s):
    """e (..., N); s skaler ya da (..., 1). Döner: n, sapma çıkmış e."""
    w = 1 / ((SD * k) ** 2 + s ** 2) * np.ones_like(e); r = np.array(e, float)
    for b in np.unique(baz):
        i = baz == b; r[..., i] -= ((w * e)[..., i].sum(-1) / w[..., i].sum(-1))[..., None]
    return r * np.sqrt(w), r
rms = lambda n: np.sqrt((n ** 2).mean(-1))

def sanal(k, baz, s, dof, kat=1., N=20000, tohum=1):
    g = np.random.default_rng(tohum); e = g.normal(size=(N, len(k))) * np.sqrt((SD * k) ** 2 + s ** 2) * kat
    return coz(e, k, baz, s * np.sqrt(g.chisquare(dof, (N, 1)) / dof))[0]

def sd_kestir(e, k, baz, s):
    def L(x):
        v = (x * k) ** 2 + s ** 2; t = 0.
        for b in np.unique(baz):
            i = baz == b; m = (e[i] / v[i]).sum() / (1 / v[i]).sum(); t += (np.log(v[i]) + (e[i] - m) ** 2 / v[i]).sum() + np.log((1 / v[i]).sum())
        return t
    return minimize_scalar(L, bounds=(0, 3), method="bounded").x

def cozum(e, k, baz, s, dof, yaz=True):
    n, r = coz(e, k, baz, s); y = sanal(k, baz, s, dof); alt, ust = np.percentile(rms(y), [2.5, 97.5])
    guc = np.mean((rms(sanal(k, baz, s, dof, 1.5, tohum=2)) > ust)); buy = int((abs(n) > 3).sum())
    if yaz: print(f"sref {s:.1f} mm: RMS(n) {rms(n):.2f}, bant {alt:.2f}-{ust:.2f}, |n|>3: {buy} -> {'GEÇTİ' if alt <= rms(n) <= ust and buy <= 1 else 'KALDI'} | hata 1,5 kat olsa yakalama %{100 * guc:.0f}")
    return n, r, (alt, ust)

if __name__ == "__main__":
    D, p1 = veri(); e, k, baz, m = (np.array([d[a] for d in D]) for a in ("e", "k", "baz", "mesafe"))
    print("SAHTE VERİ (modelin dediği hata + 30 mm sapma): ", end="")
    g = np.random.default_rng(7); T = [rms(coz(g.normal(size=18) * np.sqrt((SD * k) ** 2 + 7.5 ** 2) + 30, k, baz, 7.5)[0]) for _ in range(3000)]
    print(f"RMS(n) ortalaması {np.mean(T):.2f} (beklenen ~{(16 / 18) ** .5:.2f})")
    h = [sd_kestir(g.normal(size=18) * np.sqrt((1. * k) ** 2 + 7.5 ** 2) + 30, k, baz, 7.5) for _ in range(300)]; print(f"  gerçek sigma_d 1,00 iken kestirim ortancası {np.median(h):.2f}")
    print("Jacobian / basit formül:", np.round([d["k"] / d["basit"] for d in D], 2)); print("P1 farkları", p1.round(1), "std", p1.std(ddof=1).round(1), "ilk hariç", p1[1:].std(ddof=1).round(1))
    s = p1.std(ddof=1); n, r, bant = cozum(e, k, baz, s, 3); cozum(e, k, baz, p1[1:].std(ddof=1), 2)
    for b in (1., .25):
        i = baz == b; w = 1 / ((SD * k[i]) ** 2 + s * s); A = np.c_[np.ones(9), [d["disp"] for d in np.array(D)[i]]]; C = np.linalg.inv(A.T * w @ A); c = C @ (A.T * w @ e[i])
        print(f"baz {b}: sapma {(w * e[i]).sum() / w.sum():+.1f}±{w.sum() ** -.5:.1f} mm, RMS(n) {rms(n[i]):.2f}, ham RMS {rms(e[i]):.1f}, sapmasız {rms(r[i]):.1f} mm, disparite ofseti {c[1]:+.2f}±{C[1, 1] ** .5:.2f} px")
    a = SD * k >= 3 * s; print("sigma>=3 sref noktalar:", [(d["baz"], d["nokta"]) for d, q in zip(D, a) if q], f"RMS(n) {rms(n[a]):.2f}" if a.any() else "")
    x = sd_kestir(e, k, baz, s); g = np.random.default_rng(3); y = []
    for _ in range(1500):
        q = g.normal(size=18) * np.sqrt((x * k) ** 2 + s * s); y.append(sd_kestir(q, k, baz, s * np.sqrt(g.chisquare(3) / 3)))
    print(f"sigma_d {x:.2f} px, %95 {np.percentile(y, 2.5):.2f}-{np.percentile(y, 97.5):.2f}")
    with open(os.path.join(B, "nokta_sonuc.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow("baz_m nokta mesafe_mm fark_mm sapmasiz_mm model_sigma_mm titreme_mm n".split())
        for d, q, t in zip(D, r, n):
            z = [d["baz"], d["nokta"], round(d["mesafe"], 1), round(d["e"], 1), round(q, 1), round(SD * d["k"], 1), round(d["titreme"], 2), round(t, 2)]; w.writerow(z); print(*z, d["n_kare"])
    # Sonradan eklenen sınama (ana karar değil): aynı noktanın iki ölçümü arasındaki farktan bağımsız sref
    f2 = []; ham = {(d["baz"], d["nokta"]): d["e"] for d in D}
    for b, kk in ((1., "B100"), (.25, "B025")):
        oz = {(x["nokta"], x["tekrar"]): 1000 * float(x["mesafe_m"]) for x in oku(f"olcum_{kk}/ozet.csv")}
        for x in oku(f"kontrol_lazer_{kk}.csv"): f2.append(oz[x["nokta"], x["tekrar"]] - 1000 * float(x["lazer_m"]) - YARICAP - ham[b, x["nokta"]])
    f2 = np.array(f2); s2 = (np.mean(f2 ** 2) / 2) ** .5; print("tekrar farkları", f2.round(1), f"-> sref {s2:.1f} mm ({len(f2)} çift)"); cozum(e, k, baz, s2, len(f2))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "text.color": "#0b0b0b", "axes.edgecolor": "#8a8a85"})
    vir = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")); renk = {1.: "#257de0", .25: "#f47230"}; isa = {1.: "o", .25: "s"}; ad = {1.: "B = 1 m", .25: "B = 0,25 m"}; z = np.linspace(1.2, 5.3, 100)
    F, ax = plt.subplots(figsize=(8, 4.8))
    for b in (1., .25):
        i = baz == b; bm = {1.: 1.0038, .25: .2517}[b]
        ax.plot(z, (((1000 * z * z * .5 * 2 ** .5 / (1431 * bm)) ** 2 + s * s) ** .5) / 10, color=renk[b], lw=2, label=f"{ad[b]}: model + σ_ref (1σ)")
        ax.plot(m[i] / 1000, abs(r[i]) / 10, isa[b], color=renk[b], zorder=3 + (b == 1), ms={1.: 7, .25: 10}[b], mec="white", mew=1.5, label=f"{ad[b]}: ölçüm")
    ax.axhline(s / 10, color="#8a8a85", lw=1, ls="--", label="σ_ref (lazer + yerleştirme)"); ax.set(xlabel="Mesafe (m)", ylabel="Mesafe hatası, mutlak (cm)", ylim=(0, 6), xlim=(1.1, 5.4))
    ax.set_title("A deneyi: ölçülen hata ve model (baz başına sabit sapma çıkarılmış)", loc="left", fontsize=12); ax.legend(frameon=False, fontsize=10, loc="upper left"); ax.grid(axis="y", color="#e6e6e2"); ax.set_axisbelow(True); ax.xaxis.set_major_formatter(vir); F.tight_layout(); F.savefig(os.path.join(B, "grafik1_hata_mesafe.png"), dpi=300)
    F, ax = plt.subplots(figsize=(8, 4.8))
    for y, st in ((0, "-"), (2, "--"), (-2, "--"), (3, ":"), (-3, ":")): ax.axhline(y, color="#8a8a85", lw=1, ls=st)
    for b in (1., .25): ax.plot(m[baz == b] / 1000, n[baz == b], isa[b], color=renk[b], ms=8, mec="white", mew=1.5, label=ad[b])
    for d, q in zip(D, n):
        if abs(q) > 1.8: ax.annotate(d["nokta"], (d["mesafe"] / 1000, q), xytext=(8, 0), textcoords="offset points", va="center")
    ax.set(xlabel="Mesafe (m)", ylabel="n = hata / beklenen hata", ylim=(-3.6, 3.6), xlim=(1.1, 5.4)); ax.set_title("Her noktanın normalize hatası (kesikli ±2, noktalı ±3)", loc="left", fontsize=12); ax.legend(frameon=False, loc="lower left"); ax.xaxis.set_major_formatter(vir); F.tight_layout(); F.savefig(os.path.join(B, "grafik2_n.png"), dpi=300)
