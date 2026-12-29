"""A deneyi (25 Aralık 2026) ana analizi — Efe Evran Ferek. Protokol 2.2. Kayıtları yalnız okur.

Kullanım:
  python analiz.py KAYIT [--cikti cikti] [--yeniden-ucgenle] [--n-sanal 20000]

Girdi (KAYIT klasörü; iki düzen de okunur):
  stereo_B025/stereo.yaml, olcum_B025/olcum.csv  (B050, B100 aynı)   ya da   B025/stereo/…, B025/olcum/…
  nokta_tablosu.csv   baz_m, nokta, …, lazer_m   (lazer_m: 3 okuma ortalaması, topun YÜZEYİNE)
  p1_lazer.csv        tekrar, lazer_m            (B = 1 m, P1'in 10 yerleştirmesi)

Yöntem:
  e_i     = (30 karenin ortalama mesafesi) − (lazer_m + 0,0335 m); mesafe iki optik merkezin ortasından top merkezine
  σ_i²    = uᵀ C u,  u = p/|p|,  C = J·(σ_px²·I₄)·Jᵀ,  J sayısal (±0,01 px), Berkay'ın Stereo.ucgenle'siyle
  σ_ref   = P1'in 10 tekrarında d = kamera mesafesi − (lazer + 0,0335) farkının std'si (tek kaynak)
  havuz   = her (baz, nokta) için tekrar = 1 (eksi tekrar = başarısız kayıt, hiçbir hesaba girmez)
  sabit sapma: baz başına ağırlıklı ortalama, w = 1/(σ_i² + σ_ref²); çıkarılır
  n_i     = e_i / √(σ_i² + σ_ref²); karar: RMS(n_i) sanal deney bandında VE |n_i| > 3 en fazla 1
  teşhis  : disparite ofseti c (e = a + c·∂R/∂u_R) ve ölçek s (e = a + s·R) baz başına; çıkarılmaz
"""
from __future__ import annotations

import sys
try:                                    # Windows konsolu (cp1254) σ, √ gibi karakterlerde çökmesin
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from stereo_model import berkay_stereo, jacobian, ucgenleyici

SIGMA_PX = 0.5                  # kamera başına, noktaya özgü sabit tespit hatası
SIGMA_D0 = np.sqrt(2) * SIGMA_PX
R_TOP = 0.0335                  # tenis topu yarıçapı (m)
RENK = {0.25: "#257de0", 0.5: "#f47230", 1.0: "#00b894"}
ISARET = {0.25: "o", 0.5: "s", 1.0: "^"}
KAYDIR = {0.25: -0.04, 0.5: 0.0, 1.0: 0.04}
NOMINAL = np.array([0.25, 0.5, 1.0])
SUTUN = {"uL_A": "uL", "vL_A": "vL", "uR_A": "uR", "vR_A": "vR", "x_m": "x_o", "y_m": "y_o", "z_m": "z_o",
         "i": "kare"}


# ---------------------------------------------------------------- biçim
def tr(x, nd=2):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(x):
        return "—"
    return f"{x:.{nd}f}".replace(".", ",").replace("-", "−")


def tr_eksen(x, _pos=None):
    return f"{x:g}".replace(".", ",").replace("-", "−")


def baz_ad(B):
    return f"B = {tr_eksen(B)} m"


def nominal(B):
    return float(NOMINAL[np.argmin(np.abs(NOMINAL - float(B)))])


# ---------------------------------------------------------------- okuma
def klasorler(kok: Path):
    """{B: (stereo_klasoru, olcum_klasoru)}; protokol 2.1 düzeni (stereo_Bxxx, olcum_Bxxx) ya da Bxxx/{stereo,olcum}."""
    sonuc = {}
    for p in kok.iterdir():
        m = re.fullmatch(r"(?:stereo_|olcum_)?B(\d{3})", p.name)
        if not (p.is_dir() and m):
            continue
        B = int(m.group(1)) / 100
        ad = f"B{m.group(1)}"
        aday = [(kok / f"stereo_{ad}", kok / f"olcum_{ad}"), (kok / ad / "stereo", kok / ad / "olcum")]
        for s, o in aday:
            if (o / "olcum.csv").exists():
                if not ((s / "stereo.yaml").exists() or any(s.glob("*.yaml"))):
                    raise SystemExit(f"{ad}: {o}/olcum.csv var ama {s} içinde stereo.yaml yok")
                sonuc[B] = (s, o)
                break
    if not sonuc:
        raise SystemExit(f"{kok} içinde olcum_B025/olcum.csv (ya da B025/olcum/olcum.csv) bulunamadı")
    return dict(sorted(sonuc.items()))


def stereo_dosyasi(s: Path):
    if (s / "stereo.yaml").exists():
        return s
    yamllar = sorted(s.glob("*.yaml"))
    if len(yamllar) != 1:
        raise SystemExit(f"{s}: stereo.yaml yok ve tek bir .yaml da yok ({[y.name for y in yamllar]})")
    return yamllar[0]


def veri_oku(kok: Path, ayar):
    """Kare tablosu (eksi tekrarsız kayıtların geçerli kareleri) ve kayıt tablosu.
    Kayıt kimliği = oturum | yazılan ad | tekrar (aynı oturumda "p3" ve "P3" ayrı sayaç tutabilir)."""
    parcalar, kayitlar, uyari = [], [], []
    dizin = klasorler(kok)
    for B, (sdir, odir) in dizin.items():
        d = pd.read_csv(odir / "olcum.csv")
        d.columns = [c.strip() for c in d.columns]
        eksik = [c for c in list(SUTUN) + ["oturum", "nokta", "tekrar", "t_L_s"] if c not in d.columns]
        if eksik:
            raise SystemExit(f"{odir}/olcum.csv: eksik sütun(lar) {eksik}")
        d = d.rename(columns=SUTUN)
        d["baz_m"], d["baz_csv_m"] = B, d["baz_m"]
        d["oturum"] = d["oturum"].astype(str)
        d["tekrar"] = pd.to_numeric(d["tekrar"], errors="coerce")
        n_eksi = d.loc[d["tekrar"] <= 0, ["oturum", "nokta", "tekrar"]].drop_duplicates().shape[0]
        if n_eksi:
            uyari.append(f"B = {tr(B)} m: {n_eksi} başarısız kayıt (eksi tekrar) dışarıda bırakıldı")
        d = d[d["tekrar"] > 0].copy()
        d["tekrar"] = d["tekrar"].astype(int)
        d["nokta_ham"] = d["nokta"].astype(str).str.strip()
        d["nokta"] = d["nokta_ham"].str.upper()
        d["kayit"] = f"B{int(B * 100):03d}|" + d["oturum"] + "|" + d["nokta_ham"] + "|" + d["tekrar"].astype(str)
        if ayar.yeniden_ucgenle:
            st = berkay_stereo(stereo_dosyasi(sdir), ayar.berkay)
            pik = d[["uL", "vL", "uR", "vR"]].notna().all(axis=1)
            sonuc = [st.ucgenle(*r) for r in d.loc[pik, ["uL", "vL", "uR", "vR"]].to_numpy(float)]
            if sonuc:
                d.loc[pik, ["x_o", "y_o", "z_o"]] = np.array([r[0] for r in sonuc])
                d.loc[pik, "epipolar_px"] = [r[2] for r in sonuc]
                d.loc[pik & (d["epipolar_px"] > 3.0), ["x_o", "y_o", "z_o"]] = np.nan
        d["gecerli"] = d[["uL", "vL", "uR", "vR", "x_o", "y_o", "z_o"]].notna().all(axis=1)
        d["R_o"] = np.sqrt(d["x_o"] ** 2 + d["y_o"] ** 2 + d["z_o"] ** 2)
        t0 = d.groupby("oturum")["t_L_s"].transform("min")
        d["_zaman"] = pd.to_datetime(d["oturum"], format="%Y%m%d_%H%M%S", errors="coerce") + \
            pd.to_timedelta(d["t_L_s"] - t0, unit="s")
        gk = d[d["gecerli"]].groupby("kayit")
        kay = d.groupby("kayit").agg(nokta=("nokta", "first"), nokta_ham=("nokta_ham", "first"),
                                     oturum=("oturum", "first"), tekrar=("tekrar", "first"),
                                     zaman=("_zaman", "min"), n_kare=("kare", "size"),
                                     epi_ortanca=("epipolar_px", "median")).reset_index()
        kay = kay.merge(gk.size().rename("n_gecerli").reset_index(), on="kayit", how="left")
        kay = kay.merge(gk[["uL", "vL", "uR", "vR"]].std().max(axis=1).rename("std_px_max").reset_index(),
                        on="kayit", how="left")
        kay["n_gecerli"] = kay["n_gecerli"].fillna(0).astype(int)
        kay["baz_m"] = B
        kay["sorun"] = ""
        kay.loc[kay["n_gecerli"] < ayar.min_kare, "sorun"] = f"geçerli kare < {ayar.min_kare}"
        kip = (kay["sorun"] == "") & (kay["std_px_max"] > ayar.kipirdama_px)
        kay.loc[kip, "sorun"] = f"kareler arası piksel std > {tr(ayar.kipirdama_px, 1)} px (hedef kıpırdamış)"
        kayitlar.append(kay)
        parcalar.append(d[d["gecerli"]])
    df = pd.concat(parcalar, ignore_index=True)
    kay = pd.concat(kayitlar, ignore_index=True)
    if df.empty:
        raise SystemExit("Hiç geçerli kare yok (epipolar > 3 px ya da top bulunamadı).\n" +
                         kay[["kayit", "n_kare", "n_gecerli", "epi_ortanca"]].to_string())
    return df, kay, dizin, uyari


def lazer_sutunu(t: pd.DataFrame, dosya: str):
    """lazer_m; yoksa lazer_1..lazer_3 ortalaması."""
    if "lazer_m" in t.columns and t["lazer_m"].notna().any():
        return pd.to_numeric(t["lazer_m"], errors="coerce")
    ok = [c for c in t.columns if re.fullmatch(r"lazer_?\d(_m)?", c)]
    if ok:
        return t[ok].apply(pd.to_numeric, errors="coerce").mean(axis=1)
    raise SystemExit(f"{dosya}: lazer_m (ya da lazer_1..3) sütunu yok")


def nokta_tablosu_oku(kok: Path, ayar):
    nt = Path(ayar.nokta_tablosu) if ayar.nokta_tablosu else kok / "nokta_tablosu.csv"
    if not nt.exists():
        raise SystemExit(f"Nokta tablosu yok: {nt}")
    t = pd.read_csv(nt)
    t.columns = [c.strip() for c in t.columns]
    t["nokta"] = t["nokta"].astype(str).str.strip().str.upper()
    t["lazer"] = lazer_sutunu(t, nt.name)
    t = t[t["lazer"].notna()].copy()                 # ölçülmeyen baz/nokta satırları (ör. 0,5 m) atlanır
    if ayar.govde_mm is not None and "not" in t.columns:
        k = t["not"].astype(str).str.contains(r"DUZELTILDI \+86", regex=True)
        t.loc[k, "lazer"] += (ayar.govde_mm - 86.0) / 1000
    t["R_ref"] = t["lazer"] + R_TOP
    if "baz_m" in t.columns:
        t["baz_m"] = t["baz_m"].map(nominal)
        return t, ["baz_m", "nokta"]
    return t, ["nokta"]


# ---------------------------------------------------------------- istatistik çekirdekleri
def agirlikli_sapma(e, w, baz_idx, nb):
    sw = np.bincount(baz_idx, w, nb)
    return np.bincount(baz_idx, w * e, nb) / sw, 1 / np.sqrt(sw)


def dogru_uydur(e, g, w):
    """e = a + c·g, ağırlıklı EKK → (a, c, se_a, se_c, χ²/ν)."""
    X = np.column_stack([np.ones_like(g), g])
    A = X.T @ (w[:, None] * X)
    cov = np.linalg.inv(A)
    beta = cov @ X.T @ (w * e)
    r = e - X @ beta
    return beta[0], beta[1], np.sqrt(cov[0, 0]), np.sqrt(cov[1, 1]), float(r @ (w * r)) / max(len(e) - 2, 1)


def izdusum_matrisleri(baz_idx, w, ek=None):
    """Baz başına ağırlıklı EKK artık izdüşümü: e_art = e − P·e. ek: ek regresör (None → yalnız sabit)."""
    P = []
    for b in range(baz_idx.max() + 1):
        k = np.where(baz_idx == b)[0]
        X = np.ones((len(k), 1)) if ek is None else np.column_stack([np.ones(len(k)), ek[k]])
        W = w[k]
        P.append((k, X @ np.linalg.inv(X.T @ (W[:, None] * X)) @ (X.T * W)))
    return P


def artik(e, P):
    """e: (..., N). Her bazda izdüşüm çıkarılır."""
    r = e.copy()
    for k, Pb in P:
        r[..., k] = e[..., k] - e[..., k] @ Pb.T
    return r


def sanal_deney(sz, P, s_ref, nu_ref, payda, carpan, n, rng, blok=5000):
    """RMS(n_i) ve |n_i|>3 sayısı dağılımı. Gerçek σ_ref = s·√(ν/χ²_ν) (ölçülen değerin belirsizliği);
    analizci ölçülen σ_ref ile hesaplar. Her noktanın lazer hatası bağımsız (her nokta ayrı ölçülür)."""
    rms, say = [], []
    for b0 in range(0, n, blok):
        m = min(blok, n - b0)
        sref_g = s_ref * np.sqrt(nu_ref / rng.chisquare(nu_ref, m))[:, None]
        e = rng.standard_normal((m, len(sz))) * sz * carpan + rng.standard_normal((m, len(sz))) * sref_g
        ni = artik(e, P) / payda
        rms.append(np.sqrt((ni ** 2).mean(1)))
        say.append((np.abs(ni) > 3).sum(1))
    return np.concatenate(rms), np.concatenate(say)


def sigma_d_ml(e, k, baz_idx, sref):
    """e_i ~ N(a_baz, k_i²σ_d² + σ_ref²); a_baz profil. σ_d için en çok olabilirlik."""
    nb = baz_idx.max() + 1

    def nll(sd):
        v = k ** 2 * sd ** 2 + sref ** 2
        a, _ = agirlikli_sapma(e, 1 / v, baz_idx, nb)
        r = e - a[baz_idx]
        return 0.5 * np.sum(np.log(v) + r ** 2 / v)

    return float(minimize_scalar(nll, bounds=(1e-4, 10.0), method="bounded", options={"xatol": 1e-5}).x)


def sigma_d_guven(sd_hat, k, baz_idx, s_ref, nu_ref, n, rng):
    tahmin = np.empty(n)
    for j in range(n):
        sref_g = s_ref * np.sqrt(nu_ref / rng.chisquare(nu_ref))
        e = rng.standard_normal(len(k)) * k * sd_hat + rng.standard_normal(len(k)) * sref_g
        tahmin[j] = sigma_d_ml(e, k, baz_idx, s_ref)
    return tahmin


# ---------------------------------------------------------------- ana akış
def analiz(ayar):
    kok = Path(ayar.veri)
    cikti = Path(ayar.cikti); cikti.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(ayar.seed)
    df, kay, dizin, uyari = veri_oku(kok, ayar)
    bazlar = sorted(df["baz_m"].unique())
    st = {B: berkay_stereo(stereo_dosyasi(dizin[B][0]), ayar.berkay) for B in bazlar}
    ucg = {B: ucgenleyici(st[B]) for B in bazlar}

    # --- kayıt (yerleştirme) özeti
    g = df.groupby(["baz_m", "nokta", "kayit"], sort=False)
    n = g.agg(tekrar=("tekrar", "first"), oturum=("oturum", "first"), n_kare=("kare", "size"),
              uL=("uL", "mean"), vL=("vL", "mean"), uR=("uR", "mean"), vR=("vR", "mean"),
              x=("x_o", "mean"), y=("y_o", "mean"), z=("z_o", "mean"),
              R_olcum=("R_o", "mean"), std_R=("R_o", "std")).reset_index()
    n = n.merge(kay[["kayit", "zaman", "std_px_max", "sorun"]], on="kayit", how="left")
    n = n.sort_values("zaman").reset_index(drop=True)

    # --- modelin beklediği hata: mesafe yönünde
    for B in bazlar:
        k = (n["baz_m"] == B).to_numpy()
        J = jacobian(ucg[B], n.loc[k, ["uL", "vL", "uR", "vR"]].to_numpy())
        C = SIGMA_PX ** 2 * J @ J.transpose(0, 2, 1)
        p = n.loc[k, ["x", "y", "z"]].to_numpy()
        u = p / np.linalg.norm(p, axis=1, keepdims=True)
        n.loc[k, "sigma_R"] = np.sqrt(np.einsum("ni,nij,nj->n", u, C, u))
        n.loc[k, "sigma_3B"] = np.sqrt(np.trace(C, axis1=1, axis2=2))
        n.loc[k, "g_c"] = np.einsum("ni,ni->n", u, J[:, :, 2])        # ∂R/∂u_R: disparite ofsetine duyarlılık
        n.loc[k, "f_px"] = st[B].f
        n.loc[k, "B_olcum_m"] = st[B].baz_m
    n["sigma_R_basit"] = n["z"] ** 2 * SIGMA_D0 / (n["f_px"] * n["B_olcum_m"])
    n["jac_oran"] = n["sigma_R"] / n["sigma_R_basit"]
    n["k_i"] = n["sigma_R"] / SIGMA_D0

    # --- σ_ref: P1'in tekrarları (B = 1 m) ile p1_lazer.csv
    s_ref, nu_ref, kay_ref, p1 = sigma_ref_hesap(kok, n, ayar)

    # --- gerçek değer: nokta tablosundaki lazer (+ yarıçap)
    t, anahtar = nokta_tablosu_oku(kok, ayar)

    # --- ana havuz: tekrar = 1; lazeri başka tekrara ait noktalarda o tekrar (--lazer-tekrar)
    istenen = pd.Series(1, index=n.index)
    for B_, p_, k_ in ayar.lazer_tekrar_liste:
        istenen[(n["baz_m"] == B_) & (n["nokta"] == p_)] = k_
        uyari.append(f"B = {tr(B_)} m, {p_}: lazer tekrar {k_}'ye ait → havuzda kamera kaydı da tekrar {k_}")
    havuz = n[n["tekrar"] == istenen].copy()
    tablodaki = t[anahtar].drop_duplicates()
    disari = havuz.merge(tablodaki, on=anahtar, how="left", indicator=True)
    disari = disari.loc[disari["_merge"] == "left_only", ["baz_m", "nokta"]].drop_duplicates().values.tolist()
    if disari:
        uyari.append(f"Nokta tablosunda lazeri olmayan kayıtlar havuz dışı: {disari}")
        havuz = havuz.merge(tablodaki, on=anahtar, how="inner")
    cift = havuz[havuz.duplicated(["baz_m", "nokta"], keep=False)]
    if len(cift):
        for (B, p_), grp in cift.groupby(["baz_m", "nokta"]):
            uyari.append(f"B = {tr(B)} m, {p_}: {len(grp)} ayrı 'tekrar 1' kaydı var (büyük/küçük harf ya da "
                         f"program yeniden açılmış olabilir); zamanca ilki alındı: {grp['kayit'].iloc[0]}")
        havuz = havuz.drop_duplicates(["baz_m", "nokta"], keep="first")
    for _, r in havuz[havuz["sorun"] != ""].iterrows():
        uyari.append(f"HAVUZDA SORUNLU KAYIT: B = {tr(r['baz_m'])} m, {r['nokta']} tekrar 1 — {r['sorun']}"
                     + (" → --sorunlulari-at ile atıldı" if ayar.sorunlulari_at else " (havuzda bırakıldı)"))
    if ayar.sorunlulari_at:
        havuz = havuz[havuz["sorun"] == ""]
    havuz = havuz.merge(t[anahtar + ["lazer", "R_ref"]], on=anahtar, how="left")
    bos = havuz.loc[havuz["R_ref"].isna(), ["baz_m", "nokta"]].values.tolist()
    if bos:
        raise SystemExit(f"Nokta tablosunda lazer_m boş ya da satır yok (baz, nokta): {bos}")
    beklenen = t[anahtar].drop_duplicates() if "baz_m" in anahtar else None
    if beklenen is not None:
        eksik = beklenen.merge(havuz[["baz_m", "nokta"]], how="left", indicator=True)
        eksik = eksik.loc[eksik["_merge"] == "left_only", ["baz_m", "nokta"]].values.tolist()
        if eksik:
            uyari.append(f"Nokta tablosunda olup havuzda olmayan (tekrar = 1 geçerli kaydı yok): {eksik}")
    havuz = havuz.sort_values(["baz_m", "R_ref"]).reset_index(drop=True)
    havuz["e"] = havuz["R_olcum"] - havuz["R_ref"]

    baz_idx = havuz["baz_m"].map({B: i for i, B in enumerate(bazlar)}).to_numpy()
    nb = len(bazlar)
    sz = havuz["sigma_R"].to_numpy()
    e = havuz["e"].to_numpy()
    w = 1 / (sz ** 2 + s_ref ** 2)
    payda = np.sqrt(sz ** 2 + s_ref ** 2)

    # --- sabit sapma (çıkarılır)
    a_baz, se_a = agirlikli_sapma(e, w, baz_idx, nb)
    havuz["sabit_sapma"] = a_baz[baz_idx]
    havuz["e_duz"] = e - a_baz[baz_idx]
    havuz["n_i"] = havuz["e_duz"] / payda
    ni = havuz["n_i"].to_numpy()
    rms = float(np.sqrt(np.mean(ni ** 2)))
    say3 = int((np.abs(ni) > 3).sum())

    # --- sanal deney: bant ve güç
    P0 = izdusum_matrisleri(baz_idx, w)
    r0, c0 = sanal_deney(sz, P0, s_ref, nu_ref, payda, 1.0, ayar.n_sanal, rng)
    alt, ust = np.percentile(r0, [2.5, 97.5])
    kaldi0 = float(np.mean((r0 < alt) | (r0 > ust) | (c0 > 1)))
    r1, c1 = sanal_deney(sz, P0, s_ref, nu_ref, payda, 1.5, ayar.n_sanal, rng)
    guc = float(np.mean((r1 < alt) | (r1 > ust) | (c1 > 1)))
    gecti_1, gecti_2 = alt <= rms <= ust, say3 <= 1

    ayirt = sz >= 3 * s_ref
    rms_ayirt = float(np.sqrt(np.mean(ni[ayirt] ** 2))) if ayirt.any() else float("nan")
    baz_rms = {B: float(np.sqrt(np.mean(ni[baz_idx == i] ** 2))) for i, B in enumerate(bazlar)}

    # --- σ_d
    kk = havuz["k_i"].to_numpy()
    sd_hat = sigma_d_ml(e, kk, baz_idx, s_ref)
    boot = sigma_d_guven(max(sd_hat, 1e-3), kk, baz_idx, s_ref, nu_ref, ayar.n_boot, rng)
    q_lo, q_hi = np.percentile(boot, [2.5, 97.5])
    sd_lo, sd_hi = sd_hat ** 2 / q_hi, sd_hat ** 2 / max(q_lo, 1e-6)      # çarpımsal pivot

    # --- teşhis: kalibrasyon kaynaklı sistematik (baz başına; çıkarılmaz)
    gc = havuz["g_c"].to_numpy()
    Rr = havuz["R_ref"].to_numpy()
    kal = []
    for i, B in enumerate(bazlar):
        k = baz_idx == i
        a1, c, _, sc, chi_c = dogru_uydur(e[k], gc[k], w[k])
        a2, s_, _, ss, chi_s = dogru_uydur(e[k], Rr[k], w[k])
        kal.append({"baz_m": B, "c_px": c, "se_c_px": sc, "chi2_c": chi_c, "c_anlamli": abs(c) > 2 * sc,
                    "olcek_yuzde": 100 * s_, "se_olcek_yuzde": 100 * ss, "chi2_s": chi_s,
                    "olcek_anlamli": abs(s_) > 2 * ss, "a_c": a1, "a_s": a2,
                    "tek_yon_oran": float(max(np.mean(havuz.loc[k, "e_duz"] > 0), np.mean(havuz.loc[k, "e_duz"] < 0)))})
    # kalibrasyon terimi çıkarılınca RMS(n_i) — teşhis, kendi bandıyla
    tes_rms = {}
    for ad, ek in (("c", gc), ("olcek", Rr)):
        P = izdusum_matrisleri(baz_idx, w, ek)
        n_art = artik(e, P) / payda
        rr, _ = sanal_deney(sz, P, s_ref, nu_ref, payda, 1.0, ayar.n_sanal // 2, rng)
        tes_rms[ad] = (float(np.sqrt(np.mean(n_art ** 2))), *np.percentile(rr, [2.5, 97.5]),
                       int((np.abs(n_art) > 3).sum()))

    # yana bağlı eğilim: e = a + b·(x/R)
    yan = []
    for i, B in enumerate(bazlar):
        k = baz_idx == i
        xr = (havuz.loc[k, "x"] / havuz.loc[k, "R_olcum"]).to_numpy()
        a_, b_, _, sb_, chi_ = dogru_uydur(e[k], xr, w[k])
        yan.append({"baz_m": B, "egim_mm": b_ * 1e3, "se_mm": sb_ * 1e3, "anlamli": abs(b_) > 2 * sb_})
    tes_rms["yan"] = (lambda P: (float(np.sqrt(np.mean((artik(e, P) / payda) ** 2))),
                                 *np.percentile(sanal_deney(sz, P, s_ref, nu_ref, payda, 1.0, ayar.n_sanal // 2, rng)[0], [2.5, 97.5]),
                                 int((np.abs(artik(e, P) / payda) > 3).sum())))(
        izdusum_matrisleri(baz_idx, w, (havuz["x"] / havuz["R_olcum"]).to_numpy()))
    # kontrol tekrarları: kontrol_lazer_Bxxx.csv (nokta, tekrar, lazer_m) — ilk ölçümün yerine geçmez
    kontrol = []
    for B in bazlar:
        yol = kok / f"kontrol_lazer_B{int(round(B * 100)):03d}.csv"
        if not yol.exists():
            continue
        kl = pd.read_csv(yol); kl.columns = [c.strip() for c in kl.columns]
        kl["nokta"] = kl["nokta"].astype(str).str.upper(); kl["lazer"] = lazer_sutunu(kl, yol.name)
        for _, r in kl.iterrows():
            kk = n[(n["baz_m"] == B) & (n["nokta"] == r["nokta"]) & (n["tekrar"] == int(r["tekrar"]))]
            ilk = havuz[(havuz["baz_m"] == B) & (havuz["nokta"] == r["nokta"])]
            if len(kk) and len(ilk):
                d2 = kk["R_olcum"].iloc[0] - (r["lazer"] + R_TOP)
                kontrol.append({"baz_m": B, "nokta": r["nokta"], "tekrar": int(r["tekrar"]),
                                "e_ilk_mm": ilk["e"].iloc[0] * 1e3, "e_tekrar_mm": d2 * 1e3,
                                "fark_mm": (d2 - ilk["e"].iloc[0]) * 1e3,
                                "sigma_R_mm": ilk["sigma_R"].iloc[0] * 1e3})
    kontrol_sref = {}
    for B in bazlar:
        f_ = [k["fark_mm"] for k in kontrol if k["baz_m"] == B]
        if f_:
            kontrol_sref[str(B)] = (float(np.sqrt(np.mean(np.square(f_)) / 2)), len(f_))

    # baz ölçekleme (3–5 m), σ_ref karesel çıkarılmış
    olc = {}
    for B in bazlar:
        k = (havuz["baz_m"] == B) & (havuz["R_ref"] >= 2.9)
        if k.sum():
            r_ = np.sqrt(np.mean(havuz.loc[k, "e_duz"] ** 2))
            olc[B] = (np.sqrt(max(r_ ** 2 - s_ref ** 2, 0.0)), np.sqrt(np.mean(havuz.loc[k, "sigma_R"] ** 2)))
    oran_olc = olc[0.25][0] / olc[1.0][0] if 0.25 in olc and 1.0 in olc and olc[1.0][0] > 0 else float("nan")
    oran_model = olc[0.25][1] / olc[1.0][1] if 0.25 in olc and 1.0 in olc else float("nan")

    # P3 baş–son kararlılığı (lazer bir kez okunduğu için kamera mesafesi karşılaştırılır)
    p3 = []
    for B in bazlar:
        tt = n[(n["baz_m"] == B) & (n["nokta"] == "P3")].sort_values("zaman")
        if len(tt) >= 2:
            d = tt["R_olcum"].iloc[-1] - tt["R_olcum"].iloc[0]
            esik = 2 * tt["sigma_R"].iloc[0]
            p3.append({"baz_m": B, "fark_mm": d * 1e3, "esik_mm": esik * 1e3, "kipirdadi": abs(d) > esik})
    x0 = havuz["x"].abs() < 0.1
    jac_sapma = float((havuz.loc[x0, "jac_oran"] - 1).abs().max()) if x0.any() else float("nan")

    # ------------------------------------------------------------ çıktılar
    cik = havuz[["baz_m", "nokta", "oturum", "tekrar", "n_kare", "x", "y", "z", "R_olcum", "lazer", "R_ref",
                 "e", "std_R", "sabit_sapma", "e_duz", "sigma_R", "sigma_R_basit", "jac_oran", "sigma_3B",
                 "g_c", "n_i", "std_px_max", "sorun"]].copy()
    for c in ["e", "std_R", "sabit_sapma", "e_duz", "sigma_R", "sigma_R_basit", "sigma_3B"]:
        cik[c + "_mm"] = cik.pop(c) * 1e3
    cik["sigma_R_ge_3sref"] = ayirt
    cik.round(5).to_csv(cikti / "nokta_tablosu.csv", sep=";", decimal=",", index=False, encoding="utf-8-sig")
    n.drop(columns=["zaman"]).assign(zaman=n["zaman"].astype(str)).round(5).to_csv(
        cikti / "kayit_tablosu.csv", sep=";", decimal=",", index=False, encoding="utf-8-sig")
    pd.DataFrame([
        {"olcut": "(1) RMS(n_i) kabul bandında", "deger": tr(rms, 3), "esik": f"[{tr(alt, 3)}; {tr(ust, 3)}]",
         "sonuc": "GEÇTİ" if gecti_1 else "KALDI"},
        {"olcut": "(2) |n_i| > 3 olan nokta sayısı ≤ 1", "deger": str(say3), "esik": "≤ 1",
         "sonuc": "GEÇTİ" if gecti_2 else "KALDI"},
        {"olcut": "Genel karar", "deger": "", "esik": "", "sonuc": "GEÇTİ" if gecti_1 and gecti_2 else "KALDI"},
    ]).to_csv(cikti / "karar_tablosu.csv", sep=";", index=False, encoding="utf-8-sig")

    sonuc = {
        "nokta_sayisi": int(len(havuz)), "nokta_sayisi_baz": {str(B): int((baz_idx == i).sum()) for i, B in enumerate(bazlar)},
        "rms_ni": rms, "bant": [float(alt), float(ust)], "say_ni_gt3": say3, "gecti": bool(gecti_1 and gecti_2),
        "birinci_tur_hata": kaldi0, "guc_1_5x": guc,
        "rms_ni_baz": {str(B): v for B, v in baz_rms.items()}, "rms_ni_ayirt": rms_ayirt, "ayirt_nokta": int(ayirt.sum()),
        "sigma_ref_mm": s_ref * 1e3, "nu_ref": nu_ref, "sigma_ref_kaynak": kay_ref,
        "sigma_d_px": sd_hat, "sigma_d_ga": [float(sd_lo), float(sd_hi)], "sigma_d_boot_ort": float(boot.mean()),
        "sabit_sapma_mm": {str(B): (a_baz[i] * 1e3, se_a[i] * 1e3) for i, B in enumerate(bazlar)},
        "kalibrasyon": kal, "teshis_rms": tes_rms, "olcekleme_olc": oran_olc, "olcekleme_model": oran_model,
        "p3": p3, "kontrol": kontrol, "kontrol_sref": kontrol_sref, "yan": yan, "jac_x0_max_sapma": jac_sapma,
        "f_px": {str(B): st[B].f for B in bazlar}, "B_olcum_m": {str(B): st[B].baz_m for B in bazlar},
        "uyari": uyari, "yeniden_ucgenlendi": bool(ayar.yeniden_ucgenle),
        "atilan_kayit": kay.loc[kay["sorun"] != "", ["kayit", "n_gecerli", "std_px_max", "sorun"]].astype(str).values.tolist(),
    }
    (cikti / "sonuc.json").write_text(json.dumps(sonuc, indent=2, default=float, ensure_ascii=False), encoding="utf-8")
    ozet_yaz(cikti / "ozet.txt", sonuc, ayar, p1)
    grafik1(havuz, st, bazlar, s_ref, cikti / "grafik1_hata_mesafe.png")
    grafik2(havuz, bazlar, cikti / "grafik2_ni.png")
    grafik3(havuz, bazlar, s_ref, kal, cikti / "grafik3_kalibrasyon_teshisi.png")
    return sonuc


def sigma_ref_hesap(kok: Path, n, ayar):
    if ayar.sigma_ref is not None:
        return ayar.sigma_ref, max(ayar.n_ref - 1, 1), "ayar (--sigma-ref)", None
    yol = Path(ayar.p1_lazer) if ayar.p1_lazer else kok / "p1_lazer.csv"
    if not yol.exists():
        raise SystemExit(f"σ_ref için {yol} yok (tekrar, lazer_m); ya da --sigma-ref ver")
    pl = pd.read_csv(yol)
    pl.columns = [c.strip() for c in pl.columns]
    pl["lazer"] = lazer_sutunu(pl, yol.name)
    pl["tekrar"] = pd.to_numeric(pl["tekrar"], errors="coerce")
    tt = n[(n["baz_m"] == 1.0) & (n["nokta"] == "P1")]
    tt = tt.sort_values("zaman").drop_duplicates("tekrar", keep="first")
    if ayar.sref_tekrarlar:
        tt = tt[tt["tekrar"].isin(ayar.sref_tekrarlar)]
    m = tt.merge(pl[["tekrar", "lazer"]], on="tekrar", how="inner")
    if len(m) < 2:
        raise SystemExit(f"σ_ref: B = 1 m P1 kayıtlarıyla p1_lazer.csv eşleşen tekrar sayısı {len(m)} (< 3)")
    m["d"] = m["R_olcum"] - (m["lazer"] + R_TOP)
    var_d = np.var(m["d"], ddof=1)
    var_kare = np.mean(m["std_R"] ** 2 / m["n_kare"])        # kare gürültüsünün ortalamaya katkısı
    s = float(np.sqrt(max(var_d - var_kare, 0.0)))
    return s, len(m) - 1, f"p1_lazer.csv, B = 1 m P1, tekrar {', '.join(map(str, m['tekrar']))}", m


# ---------------------------------------------------------------- özet metni
def ozet_yaz(yol, s, ayar, p1):
    L = ["A AŞAMASI ANALİZ ÖZETİ (protokol 2.2: mesafe hatası, gerçek değer lazer + 33,5 mm)", "=" * 72]
    L.append(f"Havuz: {s['nokta_sayisi']} nokta (" + ", ".join(
        f"B = {tr(float(B))} m: {v}" for B, v in s["nokta_sayisi_baz"].items()) + f");  sanal deney {ayar.n_sanal}")
    if s["yeniden_ucgenlendi"]:
        L.append("x, y, z ham piksellerden stereo.yaml ile YENİDEN üçgenlendi (--yeniden-ucgenle).")
    for u in s["uyari"]:
        L.append("UYARI: " + u)
    if s["atilan_kayit"]:
        L.append("Sorunlu kayıtlar (geçerli kare az ya da kıpırdama):")
        for k, ng, sp, nd in s["atilan_kayit"]:
            L.append(f"  {k}: {ng} geçerli kare, en büyük piksel std {tr(sp, 2)} px — {nd}")
    L.append("")
    L.append("Kalibrasyon (yalnız kontrol; rapordaki tablo Berkay'ın):")
    for B, f in s["f_px"].items():
        L.append(f"  B = {tr(float(B))} m: f = {tr(f, 1)} px, |T| = {tr(s['B_olcum_m'][B] * 1e3, 1)} mm")
    L.append("")
    L.append(f"σ_ref = {tr(s['sigma_ref_mm'], 2)} mm  [{s['sigma_ref_kaynak']}, ν = {s['nu_ref']}]")
    if p1 is not None:
        L.append("  d = kamera − (lazer + 33,5 mm), mm: " + ", ".join(tr(v * 1e3, 1) for v in p1["d"]))
    L.append("")
    L.append("KARAR (ara rapor Denk. 4.27, mesafe tanımıyla):")
    L.append(f"  (1) RMS(n_i) = {tr(s['rms_ni'], 3)}   bant [%2,5; %97,5] = [{tr(s['bant'][0], 3)}; {tr(s['bant'][1], 3)}]")
    L.append(f"  (2) |n_i| > 3 olan nokta: {s['say_ni_gt3']} (en fazla 1)")
    L.append(f"  SONUÇ: {'GEÇTİ' if s['gecti'] else 'KALDI'}")
    L.append(f"  Doğru modelde 'kaldı' olasılığı: %{tr(100 * s['birinci_tur_hata'], 1)};  test gücü (1,5×): "
             f"%{tr(100 * s['guc_1_5x'], 1)} (ara rapor/protokol: %75–90)")
    L.append("Baz başına RMS(n_i): " + ", ".join(f"B = {tr(float(B))} m: {tr(v, 3)}" for B, v in s["rms_ni_baz"].items()))
    L.append(f"σ_R ≥ 3·σ_ref alt kümesi: {s['ayirt_nokta']} nokta, RMS(n_i) = {tr(s['rms_ni_ayirt'], 3)}")
    L.append("")
    L.append(f"σ_d (en çok olabilirlik) = {tr(s['sigma_d_px'], 3)} px (varsayım {tr(SIGMA_D0, 3)} px);  "
             f"%95 GA [{tr(s['sigma_d_ga'][0], 3)}; {tr(s['sigma_d_ga'][1], 3)}] px")
    L.append("  C270 ile makullük kontrolü; kalibrasyon sistematiği varsa σ_d'ye karışır (aşağıdaki teşhise bak).")
    L.append("")
    L.append("Sabit sapma (ağırlıklı, çıkarıldı): " + ", ".join(
        f"B = {tr(float(B))} m: {tr(a, 1)} ± {tr(se, 1)} mm" for B, (a, se) in s["sabit_sapma_mm"].items()))
    L.append("")
    L.append("KALİBRASYON TEŞHİSİ (ana ölçüt değil; çıkarılmadı). Ölçek hatası (f, baz, kare boyu) e ∝ R;")
    L.append("disparite ofseti e ∝ R² (∂R/∂u_R). Anlamlı: |değer| > 2·se.")
    for k in s["kalibrasyon"]:
        L.append(f"  B = {tr(k['baz_m'])} m: ölçek {tr(k['olcek_yuzde'], 2)} ± {tr(k['se_olcek_yuzde'], 2)} % "
                 f"({'ANLAMLI' if k['olcek_anlamli'] else 'anlamlı değil'}, χ²/ν = {tr(k['chi2_s'], 2)});  "
                 f"c = {tr(k['c_px'], 3)} ± {tr(k['se_c_px'], 3)} px ({'ANLAMLI' if k['c_anlamli'] else 'anlamlı değil'}, "
                 f"χ²/ν = {tr(k['chi2_c'], 2)});  aynı işaretli nokta oranı {tr(k['tek_yon_oran'], 2)}")
    cs = [k["c_px"] for k in s["kalibrasyon"]]; ses = [k["se_c_px"] for k in s["kalibrasyon"]]
    if any(k["olcek_anlamli"] or k["c_anlamli"] for k in s["kalibrasyon"]):
        iyi = sum(k["chi2_s"] < k["chi2_c"] for k in s["kalibrasyon"])
        tutarli_c = (max(cs) - min(cs)) < 2 * np.sqrt(max(ses) ** 2 + min(ses) ** 2)
        L.append(f"  Yorum: ölçek modeli {iyi}/{len(cs)} bazda daha iyi uyuyor (küçük χ²/ν). Disparite ofseti piksel "
                 f"özelliğidir, bazlar arası {'TUTARLI' if tutarli_c else 'TUTARSIZ'} (c = " + "; ".join(tr(c, 2) for c in cs)
                 + " px). Ölçek tutarlı ve c tutarsızsa neden ölçek (f, |T|, kare_mm), piksel gürültüsü değil.")
    for ad, (r_, a_, u_, s3) in s["teshis_rms"].items():
        L.append(f"  Baz başına {dict(c='disparite ofseti', olcek='ölçek', yan='yana bağlı eğilim')[ad]} çıkarılırsa: RMS(n_i) = {tr(r_, 3)} "
                 f"(kendi bandı [{tr(a_, 3)}; {tr(u_, 3)}]), |n_i| > 3: {s3}")
    L.append(f"  Baz ölçekleme 3–5 m (σ_ref karesel çıkarılmış): B=0,25/B=1 = {tr(s['olcekleme_olc'], 2)} "
             f"(model {tr(s['olcekleme_model'], 2)})")
    L.append("")
    L.append("KONTROLLER:")
    for p in s["p3"]:
        L.append(f"  P3 baş–son mesafe farkı B = {tr(p['baz_m'])} m: {tr(p['fark_mm'], 2)} mm (eşik 2·σ_R = "
                 f"{tr(p['esik_mm'], 2)} mm) {'KIPIRDAMA!' if p['kipirdadi'] else 'kararlı'}")
    for k in s["kontrol"]:
        L.append(f"  Kontrol tekrarı B = {tr(k['baz_m'])} m {k['nokta']} (tekrar {k['tekrar']}): ilk {tr(k['e_ilk_mm'], 1)} mm, "
                 f"tekrar {tr(k['e_tekrar_mm'], 1)} mm, fark {tr(k['fark_mm'], 1)} mm (model σ_R {tr(k['sigma_R_mm'], 1)} mm)")
    for B, (v, m) in s["kontrol_sref"].items():
        L.append(f"  Kontrol tekrarlarından σ_ref ≈ RMS(fark)/√2 = {tr(v, 1)} mm (B = {tr(float(B))} m, {m} çift; "
                 f"tespit hatası yerleştirmeler arası tam sabit değilse üst sınır)")
    for y in s["yan"]:
        L.append(f"  Yana bağlı eğilim B = {tr(y['baz_m'])} m: e = a + b·(x/R), b = {tr(y['egim_mm'], 1)} ± {tr(y['se_mm'], 1)} mm "
                 f"({'anlamlı değil' if not y['anlamli'] else 'ANLAMLI' if abs(y['egim_mm']) > 3 * y['se_mm'] else 'sınırda anlamlı, 2–3 se'})")
    L.append(f"  Jacobian (x ≈ 0): Z²·σ_d/(f·B)'den en büyük sapma %{tr(100 * s['jac_x0_max_sapma'], 2)} "
             f"{'(TAMAM)' if s['jac_x0_max_sapma'] < 0.05 else '(DİKKAT > %5)'}")
    Path(yol).write_text("\n".join(L) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- grafikler
def _stil():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#888888", "axes.labelcolor": "#222222", "xtick.color": "#444444",
        "ytick.color": "#444444", "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
        "legend.frameon": False,
    })


def _tr_eksen(ax):
    ax.xaxis.set_major_formatter(FuncFormatter(tr_eksen))
    ax.yaxis.set_major_formatter(FuncFormatter(tr_eksen))


def grafik1(h, st, bazlar, sref, yol):
    _stil()
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    Rc = np.linspace(0.9, 5.3, 200)
    for B in bazlar:
        t = h[h["baz_m"] == B].copy()
        t["Rn"] = (t["R_ref"] * 2).round() / 2
        r = t.groupby("Rn").agg(R=("R_ref", "mean"), rms=("e_duz", lambda v: np.sqrt(np.mean(v ** 2)) * 1e3))
        model = Rc ** 2 * SIGMA_D0 / (st[B].f * st[B].baz_m) * 1e3
        ax.plot(Rc, model, color=RENK[B], lw=2, label=f"{baz_ad(B)}, model $\\sigma_R$")
        ax.plot(Rc, np.sqrt(model ** 2 + (sref * 1e3) ** 2), color=RENK[B], lw=1, ls=":")
        ax.plot(r["R"] + KAYDIR[B], r["rms"], ls="none", marker=ISARET[B], ms=8, color=RENK[B],
                mec="white", mew=1.2, label=f"{baz_ad(B)}, ölçülen RMS")
    ax.axhline(sref * 1e3, color="#777777", lw=1.2, ls="--")
    ax.text(5.25, sref * 1e3 * 0.86, r"$\sigma_{\mathrm{ref}}$ = " + f"{tr(sref * 1e3, 1)} mm", color="#555555",
            fontsize=9, ha="right", va="top")
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_minor_formatter(NullFormatter())
    _tr_eksen(ax)
    ax.set_xlim(0.8, 5.4)
    ax.set_xlabel("Topun kameralara uzaklığı R (m)")
    ax.set_ylabel("Mesafe hatası, RMS (mm)")
    hh, ll = ax.get_legend_handles_labels()
    hh.append(Line2D([], [], color="#555555", lw=1, ls=":"))
    ll.append(r"model ve referans birlikte, $\sqrt{\sigma_R^2+\sigma_{\mathrm{ref}}^2}$")
    ax.legend(hh, ll, fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(yol, dpi=300); plt.close(fig)


def grafik2(h, bazlar, yol):
    _stil()
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for B in bazlar:
        t = h[h["baz_m"] == B]
        ax.plot(t["R_ref"] + 1.5 * KAYDIR[B], t["n_i"], ls="none", marker=ISARET[B], ms=7, color=RENK[B],
                mec="white", mew=1.0, label=baz_ad(B))
    for y, ls, c in [(2, "--", "#999999"), (3, "-", "#c0392b")]:
        for sg in (1, -1):
            ax.axhline(sg * y, color=c, ls=ls, lw=1)
        ax.text(5.58, y, f"±{y}", va="center", ha="left", fontsize=9, color=c, clip_on=False)
    ax.axhline(0, color="#bbbbbb", lw=0.8)
    lim = max(3.6, np.abs(h["n_i"]).max() * 1.1)
    ax.set_ylim(-lim, lim); ax.set_xlim(0.8, 5.5)
    _tr_eksen(ax)
    ax.set_xlabel("Topun kameralara uzaklığı R (m)")
    ax.set_ylabel(r"Normalize hata $n_i$ (–)")
    ax.legend(fontsize=8, loc="upper left", ncol=3)
    fig.tight_layout(rect=(0, 0, 0.96, 1)); fig.savefig(yol, dpi=300); plt.close(fig)


def grafik3(h, bazlar, sref, kal, yol):
    """Baz başına işaretli mesafe hatası (sabit sapma çıkarılmış), ±1σ hata çubuğu, ölçek ve c doğruları."""
    _stil()
    fig, axs = plt.subplots(1, len(bazlar), figsize=(10, 3.6), sharey=False)
    axs = np.atleast_1d(axs)
    for ax, B, k in zip(axs, bazlar, kal):
        t = h[h["baz_m"] == B].sort_values("R_ref")
        sig = np.sqrt(t["sigma_R"] ** 2 + sref ** 2) * 1e3
        ax.errorbar(t["R_ref"], t["e_duz"] * 1e3, yerr=sig, fmt=ISARET[B], color=RENK[B], ms=5, mec="white",
                    mew=0.8, ecolor=RENK[B], elinewidth=1, capsize=2, label="ölçülen (±1σ model)")
        # uydurulan terimleri sabit sapma çıkarılmış hâlde göster: e_duz ≈ (a_s − ā) + s·R
        a_bar = t["sabit_sapma"].iloc[0]
        Rs = t["R_ref"].to_numpy()
        ax.plot(Rs, (k["a_s"] - a_bar + k["olcek_yuzde"] / 100 * Rs) * 1e3, color="#444444", lw=1.2,
                label=f"ölçek {tr(k['olcek_yuzde'], 1)} %")
        gsr = t["g_c"].to_numpy()
        ax.plot(Rs, (k["a_c"] - a_bar + k["c_px"] * gsr) * 1e3, ls="none", marker="x", ms=5, color="#444444",
                label=f"disparite ofseti c = {tr(k['c_px'], 2)} px")
        ax.axhline(0, color="#bbbbbb", lw=0.8)
        ax.set_title(baz_ad(B), fontsize=10)
        ax.set_xlabel("R (m)")
        _tr_eksen(ax)
        ax.legend(fontsize=7, loc="best")
    axs[0].set_ylabel("Mesafe hatası, sabit sapma çıkarılmış (mm)")
    fig.tight_layout(); fig.savefig(yol, dpi=300); plt.close(fig)


def argumanlar(argv=None):
    ap = argparse.ArgumentParser(description="A aşaması deney analizi (protokol 2.2)")
    ap.add_argument("veri", help="kayıt kökü: stereo_Bxxx/, olcum_Bxxx/ (ya da Bxxx/), nokta_tablosu.csv, p1_lazer.csv")
    ap.add_argument("--cikti", default="cikti")
    ap.add_argument("--nokta-tablosu", default=None)
    ap.add_argument("--p1-lazer", default=None)
    ap.add_argument("--berkay", default=str(Path(__file__).resolve().parents[3] / "software" / "stereo"),
                    help="olcum.py, kalibrasyon.py, kamera.py klasörü")
    ap.add_argument("--min-kare", type=int, default=24)
    ap.add_argument("--kipirdama-px", type=float, default=1.0)
    ap.add_argument("--sorunlulari-at", action="store_true",
                    help="tekrar = 1 olup geçerli karesi az ya da kıpırdamış kaydı havuzdan at (varsayılan: uyar, bırak)")
    ap.add_argument("--yeniden-ucgenle", action="store_true",
                    help="x, y, z ve epipolar uzaklığı ham piksellerden stereo.yaml ile yeniden hesapla")
    ap.add_argument("--sigma-ref", type=float, default=None, help="m; verilmezse p1_lazer.csv'den")
    ap.add_argument("--n-ref", type=int, default=10)
    ap.add_argument("--sref-tekrarlar", default=None, help="σ_ref için kullanılacak P1 tekrarları, ör. 2,3,4")
    ap.add_argument("--lazer-tekrar", default="", help="lazeri tekrar 1'e ait olmayan noktalar, ör. 1.00:P12=2,0.25:P11=2")
    ap.add_argument("--govde-mm", type=float, default=None,
                    help="önden ölçülen noktalarda (notta 'DUZELTILDI +86') gövde boyu; tablodaki 86 mm yerine")
    ap.add_argument("--n-sanal", type=int, default=20000)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args(argv)
    a.sref_tekrarlar = [int(x) for x in a.sref_tekrarlar.split(",")] if a.sref_tekrarlar else None
    a.lazer_tekrar_liste = []
    for parca in filter(None, a.lazer_tekrar.split(",")):
        bp, k = parca.split("=")
        B_, p_ = bp.split(":")
        a.lazer_tekrar_liste.append((nominal(float(B_)), p_.strip().upper(), int(k)))
    return a


if __name__ == "__main__":
    a = argumanlar()
    analiz(a)
    print(Path(a.cikti, "ozet.txt").read_text(encoding="utf-8"))
