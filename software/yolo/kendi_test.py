"""Kendi kameramızla bağımsız mini test: hiçbir modelin eğitimde görmediği kareler.

Üç adım:
  python kendi_test.py kaydet --ad oda1 [--kamera 0] [--aralik 0.5]
      Kamera önizlemesi açılır. BOŞLUK: kaydı başlat/durdur (aralik saniyede bir kare). q: çık.
      Kareler eğitimdeki gibi GRİ ve uzun kenar ≤ 1280 px kaydedilir. Drone'suz kareler de kaydedin
      (oda, yüz, el, eşya): yanlış alarm ölçülür.
  python kendi_test.py etiketle
      Her etiketsiz kare açılır. k: fareyle kutu çiz (ENTER/BOŞLUK onay, c iptal; aynı karede birden çok kutu
      olabilir), n: kare bitti → sonraki (hiç kutu yoksa drone'suz kare), q: çık (kaldığı yerden devam eder).
  python kendi_test.py olc --agirlik v1.pt v3.pt --esik 0.38 0.40
      Her model kendi eşiğiyle (değerlendirme betiğinin DOĞRULAMADA seçtiği F1 eşiği; testte eşik seçilmez):
      duyarlılık, kesinlik, AP50, kutu boyuna göre duyarlılık, drone'suz karelerde yanlış pozitif kare oranı.

Klasör: BEY-STAR veri setleri\\kendi_test\\{images,labels}. Dosya adı kendi__<ad>__<no>.jpg
(degerlendir.py ile aynı biçim; etiket okuma ve eşleştirme oradan).
"""
import argparse
import glob
import os
import time

import cv2
import numpy as np

import degerlendir as d

KLASOR = os.path.join(d.KOK, "kendi_test")
IMG = os.path.join(KLASOR, "images")
LBL = os.path.join(KLASOR, "labels")


def gri_kucult(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    o = 1280 / max(h, w)
    return cv2.resize(g, (round(w * o), round(h * o)), interpolation=cv2.INTER_AREA) if o < 1 else g


def kaydet(a):
    os.makedirs(IMG, exist_ok=True)
    kam = cv2.VideoCapture(a.kamera, cv2.CAP_DSHOW)
    kam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    kam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    no = len(glob.glob(os.path.join(IMG, f"kendi__{a.ad}__*.jpg")))
    kayit, son = False, 0.0
    while True:
        ok, kare = kam.read()
        if not ok:
            print("kamera okunamadı")
            break
        g = gri_kucult(kare)
        if kayit and time.time() - son >= a.aralik:
            cv2.imwrite(os.path.join(IMG, f"kendi__{a.ad}__{no:06d}.jpg"), g, [cv2.IMWRITE_JPEG_QUALITY, 95])
            no, son = no + 1, time.time()
        goster = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        cv2.putText(goster, f"{'KAYIT' if kayit else 'bekliyor'}  {a.ad}: {no} kare  (bosluk: baslat/durdur, q: cik)",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255) if kayit else (0, 200, 0), 2)
        cv2.imshow("kendi test - kayit", goster)
        t = cv2.waitKey(1) & 0xFF
        if t == ord(" "):
            kayit = not kayit
        elif t == ord("q"):
            break
    kam.release()
    cv2.destroyAllWindows()
    print(f"{no} kare: {IMG}")


def etiketle(a):
    os.makedirs(LBL, exist_ok=True)
    yollar = sorted(glob.glob(os.path.join(IMG, "*.jpg")))
    kalan = [y for y in yollar if not os.path.exists(os.path.join(LBL, os.path.basename(y)[:-4] + ".txt"))]
    print(f"{len(yollar)} kare, {len(kalan)} etiketsiz")
    for i, y in enumerate(kalan, 1):
        img = cv2.imread(y)
        H, W = img.shape[:2]
        satirlar = []
        pencere = "etiketle"
        while True:
            goster = img.copy()
            cv2.putText(goster, f"[{i}/{len(kalan)}] k: kutu ciz | n: sonraki kare | q: cik  ({len(satirlar)} kutu)",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow(pencere, goster)
            t = cv2.waitKey(0) & 0xFF
            if t == ord("k"):                              # fareyle çiz, ENTER/BOŞLUK onay, c iptal
                x, yy, w, h = cv2.selectROI(pencere, img, showCrosshair=True, fromCenter=False)
                if w > 0 and h > 0:
                    satirlar.append(f"0 {(x + w / 2) / W:.6f} {(yy + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}")
                    cv2.rectangle(img, (x, yy), (x + w, yy + h), (0, 0, 255), 2)
            elif t == ord("n"):
                break                                      # kare bitti (kutu yoksa drone'suz kare)
            elif t == ord("q"):
                cv2.destroyAllWindows()
                print("çıkıldı; kaldığı yerden devam eder (bu kare kaydedilmedi)")
                return
        with open(os.path.join(LBL, os.path.basename(y)[:-4] + ".txt"), "w") as f:
            f.write("\n".join(satirlar) + ("\n" if satirlar else ""))
    print("bitti")


def olc(a):
    from ultralytics import YOLO
    yollar = sorted(y for y in glob.glob(os.path.join(IMG, "*.jpg"))
                    if os.path.exists(os.path.join(LBL, os.path.basename(y)[:-4] + ".txt")))
    if not yollar:
        print("etiketli kare yok")
        return
    esikler = a.esik or [0.32] * len(a.agirlik)
    for agirlik, esik in zip(a.agirlik, esikler):
        model = YOLO(agirlik)
        satirlar = []
        for y, r in zip(yollar, model.predict(yollar, imgsz=640, conf=d.MIN_CONF, half=True, verbose=False,
                                              max_det=20, stream=True)):
            H, W = r.orig_shape
            cls = r.boxes.cls.cpu().numpy().astype(int)
            dr = cls == 0
            gt = d.etiket_oku(y, W, H)
            conf, tp, gt_conf = d.eslestir(gt, r.boxes.xyxy.cpu().numpy()[dr], r.boxes.conf.cpu().numpy()[dr])
            boy = np.maximum(gt[:, 2] - gt[:, 0], gt[:, 3] - gt[:, 1]) if len(gt) else np.zeros(0)
            satirlar.append({"conf": conf, "tp": tp, "gt_conf": gt_conf, "boy": boy})
        r_, p_, ng = d.pr(satirlar, esik)
        bos = [s for s in satirlar if not len(s["gt_conf"])]
        yp = sum(bool((s["conf"] >= esik).any()) for s in bos)
        print(f"\n=== {agirlik}  eşik {esik:.2f} ===")
        print(f"{len(yollar)} kare ({len(yollar) - len(bos)} drone'lu, {len(bos)} drone'suz), {ng} kutu")
        print(f"duyarlılık {100 * r_:.1f} %, kesinlik {100 * p_:.1f} %, AP50 {d.ap50(satirlar):.3f}")
        print(f"drone'suz karelerde yanlış pozitif: {yp}/{len(bos)}")
        d.boy_tablosu(print, [s for s in satirlar if len(s["boy"])] or satirlar, esik)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    alt = ap.add_subparsers(dest="is_", required=True)
    k = alt.add_parser("kaydet")
    k.add_argument("--ad", required=True, help="oturum adı (ör. oda1, telefon_yakin)")
    k.add_argument("--kamera", type=int, default=0)
    k.add_argument("--aralik", type=float, default=0.5, help="kayıtta iki kare arası saniye")
    alt.add_parser("etiketle")
    o = alt.add_parser("olc")
    o.add_argument("--agirlik", nargs="+", required=True)
    o.add_argument("--esik", nargs="+", type=float, help="her model için eşik (sırayla)")
    a = ap.parse_args()
    {"kaydet": kaydet, "etiketle": etiketle, "olc": olc}[a.is_](a)


if __name__ == "__main__":
    main()
