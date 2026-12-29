"""Bütün simülasyon zincirini baştan sona çalıştırır; özetleri kayitlar/*.txt dosyalarına yazar.

Sıra: sahne → drone uçuşları → gimbal takibi (senaryolar paralel) → üçgenleme → kalibrasyon
      → başarı ölçütü → sahne görüntüleri.
Dizüstünde (i7-12700H) takip adımı senaryo başına ~5–10 dk sürer; --video ile biraz daha uzun.

Çalıştırma:  python calistir_hepsi.py [--video] [--senaryo sekiz rastgele uzak izgara]
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

KLASOR = Path(__file__).parent
KAYIT = KLASOR / "kayitlar"
ORTAM = dict(os.environ, PYTHONIOENCODING="utf-8")


def calistir(*arg, cikti=None):
    t0 = time.time()
    print(">", " ".join(arg), flush=True)
    with open(cikti, "w", encoding="utf-8") if cikti else open(os.devnull, "w") as fh:
        r = subprocess.run([sys.executable, *arg], cwd=KLASOR, env=ORTAM, stdout=fh, stderr=subprocess.STDOUT)
    if r.returncode:
        sys.exit(f"HATA: {' '.join(arg)} (çıkış {r.returncode}); ayrıntı: {cikti}")
    print(f"  {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--senaryo", nargs="*", default=["sekiz", "rastgele", "uzak", "izgara"])
    a = ap.parse_args()
    KAYIT.mkdir(exist_ok=True)
    ek = ["--video"] if a.video else []

    calistir("istasyon.py", cikti=KAYIT / "istasyon_ozet.txt")
    calistir("sinif.py", cikti=KAYIT / "sahne_ozet.txt")
    calistir("carpisma_kontrol.py", cikti=KAYIT / "carpisma_ozet.txt")
    calistir("drone_ucus.py", *a.senaryo, *ek, cikti=KAYIT / "drone_ozet.txt")

    print("> gimbal_takip.py (paralel):", " ".join(a.senaryo), flush=True)
    t0 = time.time()
    surecler = [subprocess.Popen([sys.executable, "gimbal_takip.py", s, *ek], cwd=KLASOR, env=ORTAM,
                                 stdout=open(KAYIT / f"takip_ozet_{s}.txt", "w", encoding="utf-8"),
                                 stderr=subprocess.STDOUT) for s in a.senaryo]
    for s, p in zip(a.senaryo, surecler):
        if p.wait():
            sys.exit(f"HATA: gimbal_takip.py {s}; ayrıntı: kayitlar/takip_ozet_{s}.txt")
    print(f"  {time.time() - t0:.0f} s", flush=True)

    calistir("ucgenleme.py", *a.senaryo, cikti=KAYIT / "ucgenleme_ozet.txt")
    calistir("kalibrasyon.py", cikti=KAYIT / "kalibrasyon_ozet.txt")
    if "izgara" in a.senaryo:
        calistir("basari_olcutu.py", cikti=KAYIT / "basari_ozet.txt")
    calistir("goruntu_al.py")
    if a.video and "sekiz" in a.senaryo:
        calistir("video_sunum.py", "sekiz", cikti=KAYIT / "sunum_ozet.txt")
    print("bitti; özetler ve grafikler:", KAYIT)
