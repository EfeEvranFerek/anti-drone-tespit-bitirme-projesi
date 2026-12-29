"""YOLO11n ince ayarı (drone, tek sınıf, gri kareler). hazirla.py çıktısıyla çalışır.

Kullanım:
  python egit.py                 # tam eğitim (imgsz 640)
  python egit.py --epoch 1 --oran 0.02   # kısa deneme: verinin %2'si, 1 epoch
  python egit.py --devam         # yarıda kalan eğitimi son ağırlıktan sürdür
  python egit.py --v2 --epoch 35 --patience 100 --ad yolo11n_640_v2   # çok sınıflı v2 (hazirla_v2.py)
  python egit.py --v3 --epoch 35 --patience 100 --ad yolo11n_640_v3   # v1 + DUT + Mendeley (hazirla_v3.py)

Ayarların gerekçesi:
  - imgsz 640: GPU 4 GB (RTX 3050 Ti). 1280 süre kalırsa ayrı denenir.
  - hsv_h = hsv_s = 0: kareler gri; renk artırımı anlamsız (parlaklık hsv_v açık kalır).
  - fliplr açık, flipud kapalı: drone gökyüzünde; ters görüntü gerçek değil.
  - patience 15: doğrulama mAP'i 15 epoch iyileşmezse durur.
  - Güven eşiği burada seçilmez; değerlendirmede DOĞRULAMA setinde seçilir, test sonra bir kez ölçülür.
"""
import argparse
import os

from ultralytics import YOLO

KOK = os.environ.get("BEYSTAR_VERI", "veri")  # veri setleri klasörü
VERI = os.path.join(KOK, "yolo", "data.yaml")
CIKTI = os.path.join(KOK, "egitim")
AGIRLIK = "yolo11n.pt"  # yoksa Ultralytics indirir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epoch", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--oran", type=float, default=1.0, help="eğitim verisinin kullanılan oranı (deneme için)")
    ap.add_argument("--ad", default="yolo11n_640")
    ap.add_argument("--devam", action="store_true")
    ap.add_argument("--v2", action="store_true", help="yolo_v2 verisi, çok sınıflı (alarm yalnız drone)")
    ap.add_argument("--v3", action="store_true", help="yolo_v3 verisi: v1 + DUT Anti-UAV + Mendeley, tek sınıf")
    ap.add_argument("--patience", type=int, default=15)
    a = ap.parse_args()

    if a.devam:
        model = YOLO(os.path.join(CIKTI, a.ad, "weights", "last.pt"))
        model.train(resume=True)
        return
    model = YOLO(AGIRLIK)
    model.train(
        data=os.path.join(KOK, "yolo_v2", "data.yaml") if a.v2 else (os.path.join(KOK, "yolo_v3", "data.yaml") if a.v3 else VERI), epochs=a.epoch, imgsz=a.imgsz, batch=a.batch, fraction=a.oran,
        project=CIKTI, name=a.ad, exist_ok=False, seed=2026, deterministic=False,
        patience=a.patience, workers=4, cache=False, amp=True, single_cls=not a.v2,
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.4, fliplr=0.5, flipud=0.0, mosaic=1.0, close_mosaic=10,
        plots=True, verbose=True,
    )


if __name__ == "__main__":
    main()
