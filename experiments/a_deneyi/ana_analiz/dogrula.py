"""Betiğin toplu doğrulaması (protokol 2.2): çok sayıda sahte deney → analiz → istatistik.
Senaryolar: doğru model; 1,5× tespit hatası; c = +0,5 px; yaw 2°; kalibrasyon ölçek hatası −%4.
"""
import sys
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import shutil
import tempfile

import numpy as np

import analiz as A
import sahte_veri as S

A.grafik1 = A.grafik2 = A.grafik3 = lambda *a, **k: None   # hız için grafik yok
N = int(sys.argv[1]) if len(sys.argv) > 1 else 100


def kos(senaryo, **kw):
    out, hata = [], []
    for s in range(N):
        d = tempfile.mkdtemp()
        try:
            S.uret(d, seed=1000 + s, **kw)
            out.append(A.analiz(A.argumanlar([d, "--cikti", d + "/c", "--n-sanal", "4000", "--n-boot", "100",
                                              "--seed", str(s)])))
        except SystemExit as e:
            hata.append(str(e).splitlines()[0])
        finally:
            shutil.rmtree(d)
    g = lambda k: np.array([r[k] for r in out])
    hedef = np.sqrt(2) * 0.5 * kw.get("carpan", 1.0)
    ga = g("sigma_d_ga")
    kal = lambda k: np.array([[x[k] for x in r["kalibrasyon"]] for r in out])
    print(f"\n=== {senaryo}  (N = {N}, analiz edilemeyen {len(hata)}) ===")
    for h in sorted(set(hata)):
        print("   !", h)
    print(f"GEÇTİ oranı {g('gecti').mean():.3f};  RMS(n_i) ort {g('rms_ni').mean():.3f};  "
          f"bant ort [{g('bant')[:, 0].mean():.3f}; {g('bant')[:, 1].mean():.3f}]")
    print(f"σ_ref ort {g('sigma_ref_mm').mean():.2f} mm (gerçek {1e3 * 0.002:.2f});  σ_d ort {g('sigma_d_px').mean():.3f} "
          f"(hedef {hedef:.3f}), GA kapsama {np.mean((ga[:, 0] <= hedef) & (hedef <= ga[:, 1])):.3f}")
    print(f"ölçek % ort {np.round(kal('olcek_yuzde').mean(0), 2)}, 'anlamlı' oranı {np.round(kal('olcek_anlamli').mean(0), 2)}")
    print(f"c px ort {np.round(kal('c_px').mean(0), 3)}, 'anlamlı' oranı {np.round(kal('c_anlamli').mean(0), 2)}")
    for ad in ("c", "olcek"):
        t = np.array([r["teshis_rms"][ad] for r in out])
        print(f"{ad} çıkarılınca bant içinde oranı {np.mean((t[:, 1] <= t[:, 0]) & (t[:, 0] <= t[:, 2]) & (t[:, 3] <= 1)):.3f}")
    print(f"Jacobian x≈0 en büyük sapma {g('jac_x0_max_sapma').max():.4f}")


kos("(a) doğru model")
kos("(b) 1,5× tespit hatası", carpan=1.5)
kos("(c) c = +0,5 px", c_px=0.5)
kos("(d) yaw 2° (mesafe tanımında etkisiz olmalı)", yaw_der=2.0)
kos("(e) kalibrasyon ölçek hatası −%4", olcek=-0.04)
