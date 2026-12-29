"""BEY-STAR · prova · YOLO denemesi: tek (ya da çift) C270'de canlı tespit.

Hazır COCO modeli (yolo11n.pt), eğitim yok. Tenis topu COCO'da "sports ball" (sınıf 32). Ekranda her topun
kutusu, kutu ortası (u, v), kutu boyu ve güveni görünür; köşede tespit süresi ve hangi cihazda (GPU/CPU)
çalıştığı yazar. Bu betik yalnızca "YOLO topu görüyor mu, ne kadar uzaktan, ne hızda?" sorusu için;
ince merkez adımı ve üçgenleme sonra eklenecek.

Kullanım (software/stereo klasöründe; yolo11n.pt yoksa indirilir):
  python yolo_dene.py                          # kamera 0, pozlama 0
  python yolo_dene.py --imgsz 640              # daha hızlı, ama uzak top küçülür (aşağıya bak)
  python yolo_dene.py --hepsi                  # bütün sınıfları göster (kişi, sandalye...)

Tuşlar:
  s   o anki kareyi ve tespitleri kaydet (kayit/yolo_.../)
  a   yalnız top / bütün sınıflar
  r   istatistiği sıfırla (topu yeni yere koyunca)
  p   istatistiği terminale yaz (not almak için)
  q   çık

Titreme ölçümü: topu koy, dokunma, r'ye bas, ~2 s bekle, p'ye bas. Ekrandaki "titreme" son 30 karede kutu
ortasının standart sapması; top kıpırdamıyorsa tamamen YOLO'dan (ve görüntü gürültüsünden) gelir.

imgsz: YOLO kareyi bu boya küçültüp işler. 640'ta görüntü yarıya iner: 8 m'deki top 12 px'den 6 px'e
düşer ve kaçabilir. Varsayılan 1280 (küçültme yok).
"""
import argparse
import csv
import os
import time
from collections import deque
from datetime import datetime

from kamera import ac, yazi   # ortam değişkeni ve MSMF ayarları kamera.py'de

import cv2
import numpy as np
import torch
from ultralytics import YOLO

TOP_SINIFI = 32   # COCO "sports ball"
PENCERE = 30      # istatistik penceresi: son 30 kare (~1 s)


def istatistik(gecmis):
    """Son PENCERE karede: topun bulunduğu karelerin oranı, bulunan karelerde kutu ortasının (u, v) ve kutu
    boyunun standart sapması, v'nin aralığı (en büyük - en küçük), ortalama güven. Top dururken bunlar YOLO'nun
    kendi titremesidir. std büyük ama aralık/std ~2-4 ise titreme düzenli; aralık std'nin çok üstündeyse
    birkaç karede kutu sıçrıyor (ör. gölgeyi içine alıyor)."""
    n = len(gecmis)
    bulunan = [g for g in gecmis if g is not None]
    if len(bulunan) < 2:
        nan = float("nan")
        return dict(n=n, nb=len(bulunan), su=nan, sv=nan, sg=nan, sy=nan, v_aralik=nan, guven=nan)
    u, v, gen, yuk, guven = (np.array(x) for x in zip(*bulunan))
    return dict(n=n, nb=len(bulunan), su=u.std(ddof=1), sv=v.std(ddof=1), sg=gen.std(ddof=1),
                sy=yuk.std(ddof=1), v_aralik=v.max() - v.min(), guven=guven.mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kamera", type=int, default=0)
    ap.add_argument("--etiket", default="L", choices=["L", "R"])
    ap.add_argument("--pozlama", type=int, default=0)
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.25, help="bu güvenin altındaki tespitler gösterilmez")
    ap.add_argument("--hepsi", action="store_true", help="bütün sınıfları göster")
    ap.add_argument("--klasor", default=os.path.join("kayit", "yolo_" + datetime.now().strftime("%Y%m%d_%H%M%S")))
    a = ap.parse_args()

    gpu = torch.cuda.is_available()
    cihaz = 0 if gpu else "cpu"
    cihaz_adi = torch.cuda.get_device_name(0) if gpu else "CPU"
    print(f"YOLO cihazı: {cihaz_adi}")
    model = YOLO(a.model)

    (kam,) = ac([a.kamera], [a.etiket], a.pozlama)
    hepsi = a.hepsi
    son_no, kayit_no = -1, 0
    sureler = []
    gecmis = deque(maxlen=PENCERE)   # her kare: en güvenli topun (u, v, genişlik, yükseklik, güven) ya da None
    yaz, f = None, None
    try:
        while True:
            kare, no, pos, t = kam.son()
            if no == son_no:            # yeni kare gelmedi
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue
            son_no = no

            t0 = time.perf_counter()
            r = model.predict(kare, imgsz=a.imgsz, conf=a.conf, device=cihaz, quantize=16 if gpu else 32, verbose=False,
                              classes=None if hepsi else [TOP_SINIFI])[0]
            sure = 1000 * (time.perf_counter() - t0)
            sureler = (sureler + [sure])[-30:]

            tespitler = []
            goster = kare.copy()
            for b in r.boxes:
                x1, y1, x2, y2 = (float(v) for v in b.xyxy[0])
                sinif, guven = int(b.cls), float(b.conf)
                u, v = (x1 + x2) / 2, (y1 + y2) / 2
                tespitler.append((model.names[sinif], guven, u, v, x2 - x1, y2 - y1))
                renk = (0, 255, 255) if sinif == TOP_SINIFI else (200, 200, 200)
                cv2.rectangle(goster, (int(x1), int(y1)), (int(x2), int(y2)), renk, 2)
                cv2.drawMarker(goster, (int(u), int(v)), renk, cv2.MARKER_CROSS, 12, 1)
                yazi(goster, f"{model.names[sinif]} {guven:.2f}  ({u:.1f}, {v:.1f})  {x2 - x1:.0f}x{y2 - y1:.0f} px",
                     (int(x1), max(20, int(y1) - 8)), renk)

            toplar = [d for d in tespitler if d[0] == model.names[TOP_SINIFI]]
            en_iyi = max(toplar, key=lambda d: d[1]) if toplar else None
            gecmis.append(None if en_iyi is None else (en_iyi[2], en_iyi[3], en_iyi[4], en_iyi[5], en_iyi[1]))
            ist = istatistik(gecmis)
            oran = ist["nb"] / ist["n"] if ist["n"] else 0
            # Model kamera başına 0,5 px varsayıyor
            renk_std = (0, 255, 0) if ist["su"] == ist["su"] and max(ist["su"], ist["sv"]) < 0.5 else (0, 165, 255)
            yazi(goster, f"son {ist['n']} kare: top bulundu %{100 * oran:.0f}  ort. guven {ist['guven']:.2f}",
                 (10, 90), (0, 255, 0) if oran > 0.95 else (0, 165, 255))
            yazi(goster, f"titreme (std): u {ist['su']:.2f}  v {ist['sv']:.2f}  (v araligi {ist['v_aralik']:.1f}) px",
                 (10, 120), renk_std)
            yazi(goster, f"kutu boyu std: genislik {ist['sg']:.2f}  yukseklik {ist['sy']:.2f} px", (10, 150),
                 renk_std)

            ort = sum(sureler) / len(sureler)
            yazi(goster, f"{cihaz_adi}  imgsz {a.imgsz}  tespit {ort:.0f} ms (~{1000 / ort:.0f} kare/s)", (10, 30),
                 (0, 255, 0) if gpu else (0, 0, 255))
            yazi(goster, f"{'butun siniflar' if hepsi else 'yalniz top'}  ·  pozlama {kam.pozlama}  ·  dusen {kam.dusen}",
                 (10, 60))
            cv2.imshow("BEY-STAR YOLO", cv2.resize(goster, (960, 540)))

            tus = cv2.waitKey(1) & 0xFF
            if tus == ord("q"):
                break
            elif tus == ord("a"):
                hepsi = not hepsi
            elif tus == ord("r"):
                gecmis.clear()
            elif tus == ord("p"):
                print(f"son {ist['n']} kare: bulundu {ist['nb']} (%{100 * oran:.0f}), ort. güven {ist['guven']:.2f}, "
                      f"std u {ist['su']:.2f} px, v {ist['sv']:.2f} px (v aralığı {ist['v_aralik']:.1f} px), "
                      f"genişlik {ist['sg']:.2f} px, yükseklik {ist['sy']:.2f} px"
                      + (f", kutu {en_iyi[4]:.0f}x{en_iyi[5]:.0f} px" if en_iyi else ""))
            elif tus == ord("s"):
                if yaz is None:
                    os.makedirs(a.klasor, exist_ok=True)
                    f = open(os.path.join(a.klasor, "tespitler.csv"), "w", newline="", encoding="utf-8")
                    yaz = csv.writer(f)
                    yaz.writerow(["kayit", "dosya", "kare_no", "pos_ms", "sinif", "guven", "u_px", "v_px",
                                  "kutu_g_px", "kutu_y_px", "imgsz", "tespit_ms", "pozlama"])
                ad = f"{kayit_no:03d}_{kam.etiket}.png"
                cv2.imwrite(os.path.join(a.klasor, ad), kare)   # ham kare: ince merkez sonradan bunun üstünde
                for d in tespitler or [("", "", "", "", "", "")]:
                    yaz.writerow([kayit_no, ad, no, f"{pos:.3f}", d[0],
                                  *(f"{x:.3f}" if x != "" else "" for x in d[1:]), a.imgsz, f"{sure:.1f}",
                                  kam.pozlama])
                f.flush()
                print(f"Kayıt {kayit_no}: {len(tespitler)} tespit")
                kayit_no += 1
    finally:
        if f:
            f.close()
        kam.kapat()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
