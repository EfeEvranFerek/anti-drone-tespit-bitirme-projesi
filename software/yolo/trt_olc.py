"""TensorRT FP16 dönüşümü ve kare başına süre ölçümü (gecikme bütçesi: tespit ≤ 15 ms, Tablo 4.8).

  python trt_olc.py --agirlik <best.pt>            # 640 ve 1280 için .engine üretir, PyTorch ile karşılaştırır

Ölçülen süre = ön işleme + çıkarım + NMS (Ultralytics predict, tek kare, batch 1), resim bellekte hazır (disk okuma
yok). Isınma 30 kare, ölçüm --n kare; ortalama, ortanca ve %95. Doğruluk denetimi: aynı karelerde PyTorch ve
TensorRT kutularının IoU'su.
"""
import argparse
import os
import shutil
import sys
import time

import cv2
import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

KOK = os.environ.get("BEYSTAR_VERI", "veri")  # veri setleri klasörü


def kareler(n):
    """Test setinden, nihai kameraya en yakın boyutta (Anti-UAV, 1280×720) n kare; belleğe yüklenir."""
    yollar = [s for s in open(os.path.join(KOK, "yolo", "test.txt"), encoding="utf-8").read().split("\n")
              if os.path.basename(s).startswith("anti__")]
    sec = yollar[:: max(1, len(yollar) // n)][:n]
    return [cv2.imread(y) for y in sec]


def olc(model, imgs, imgsz, half):
    for im in imgs[:30]:
        model.predict(im, imgsz=imgsz, half=half, verbose=False, conf=0.25)
    t, sonuc = [], []
    for im in imgs:
        t0 = time.perf_counter()
        r = model.predict(im, imgsz=imgsz, half=half, verbose=False, conf=0.25)[0]
        t.append((time.perf_counter() - t0) * 1000)
        sonuc.append(r.boxes.xyxy.cpu().numpy())
    t = np.array(t)
    return t, sonuc


def iou1(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    k = max(0, x1 - x0) * max(0, y1 - y0)
    return k / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - k + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agirlik", required=True)
    ap.add_argument("--n", type=int, default=400)
    a = ap.parse_args()
    from ultralytics import YOLO

    klasor = os.path.join(os.path.dirname(os.path.abspath(a.agirlik)), "trt")
    os.makedirs(klasor, exist_ok=True)
    imgs = kareler(a.n)
    print(f"{len(imgs)} kare, boyut {imgs[0].shape[1]}×{imgs[0].shape[0]}")
    satir = []
    for imgsz in (640, 1280):
        pt = os.path.join(klasor, f"best_{imgsz}.pt")
        shutil.copy(a.agirlik, pt)
        eng = pt[:-3] + ".engine"
        if not os.path.exists(eng):
            YOLO(pt).export(format="engine", imgsz=imgsz, half=True, batch=1, device=0)
        for ad, yol, half in (("PyTorch FP16", pt, True), ("TensorRT FP16", eng, True)):
            m = YOLO(yol, task="detect")
            t, s = olc(m, imgs, imgsz, half)
            if ad.startswith("PyTorch"):
                ref = s
            else:  # doğruluk denetimi: her PyTorch kutusunun TensorRT'de en iyi eşi
                es = [max((iou1(p, q) for q in b2), default=0) for b1, b2 in zip(ref, s) for p in b1]
                n1, n2 = sum(len(x) for x in ref), sum(len(x) for x in s)
                print(f"  {imgsz}: kutu PyTorch {n1}, TensorRT {n2}; eşleşme IoU ortanca {np.median(es):.3f}, "
                      f"IoU<0,9 oranı {np.mean(np.array(es) < 0.9):.3f}")
            satir.append((ad, imgsz, t.mean(), np.median(t), np.percentile(t, 95)))
            print(f"  {ad:14s} {imgsz:5d}: ort {t.mean():5.1f} ms, ortanca {np.median(t):5.1f}, %95 "
                  f"{np.percentile(t, 95):5.1f}", flush=True)
    with open(os.path.join(klasor, "sure.txt"), "w", encoding="utf-8") as f:
        f.write("model imgsz ort_ms ortanca_ms p95_ms\n")
        for s in satir:
            f.write(f"{s[0]} {s[1]} {s[2]:.2f} {s[3]:.2f} {s[4]:.2f}\n")
    print("Bütçe: tespit ≤ 15 ms")


if __name__ == "__main__":
    main()
