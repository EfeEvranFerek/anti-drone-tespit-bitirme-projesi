"""Canlı kamera ile YOLO denemesi (gözle kontrol için).

Görüntüyü eğitimdeki gibi griye çevirir, düşük eşikle tespit yapar,
ekrana o karedeki en yüksek drone skorunu yazar.

  python canli.py                 # kamera 0, eşik 0.10
  python canli.py --kamera 1 --esik 0.2 --renkli
Çıkış: pencere seçiliyken q.
"""
import argparse
import os

import cv2
from ultralytics import YOLO

AGIRLIK = os.path.join(os.environ.get("BEYSTAR_VERI", "veri"), "egitim", "yolo11n_640_v3", "weights", "best.pt")  # v3 (22 Ara)
ALARM = 0.33  # v3: doğrulamada seçilen F1 eşiği (v1: 0.32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kamera", type=int, default=0)
    ap.add_argument("--esik", type=float, default=0.10)
    ap.add_argument("--renkli", action="store_true", help="griye çevirme (karşılaştırma için)")
    ap.add_argument("--imgsz", type=int, default=640)
    a = ap.parse_args()

    model = YOLO(AGIRLIK)
    kam = cv2.VideoCapture(a.kamera, cv2.CAP_DSHOW)
    kam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    kam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    while True:
        ok, kare = kam.read()
        if not ok:
            print("kamera okunamadı")
            break
        if not a.renkli:
            gri = cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY)
            kare = cv2.cvtColor(gri, cv2.COLOR_GRAY2BGR)

        s = model.predict(kare, conf=a.esik, imgsz=a.imgsz, verbose=False, half=True)[0]
        en_iyi = 0.0
        for kutu, skor in zip(s.boxes.xyxy.tolist(), s.boxes.conf.tolist()):
            x1, y1, x2, y2 = map(int, kutu)
            renk = (0, 0, 255) if skor >= ALARM else (0, 200, 255)  # kırmızı: alarm, turuncu: altında
            cv2.rectangle(kare, (x1, y1), (x2, y2), renk, 2)
            cv2.putText(kare, f"{skor:.2f} {x2 - x1}px", (x1, max(y1 - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, renk, 2)
            en_iyi = max(en_iyi, skor)

        yazi = f"en yuksek skor {en_iyi:.2f}  (alarm >= {ALARM})  {'renkli' if a.renkli else 'gri'}"
        cv2.putText(kare, yazi, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("YOLO canli - q ile cik", kare)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    kam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
