"""BEY-STAR · prova · ölçüm: tenis topunu iki kamerada renginden bul, üçgenle, her noktada 30 kare kaydet.

Kullanım (software/stereo klasöründe, stereo kalibrasyondan SONRA, kameralara dokunmadan):
  python olcum.py --pozlama -2 --stereo kayit/stereo --klasor kayit/olcum

Nasıl çalışır:
  - Pencerede iki kamera yan yana; bulunan top yeşil çemberle işaretli, altta anlık mesafe yazar.
  - "Esik" penceresindeki kaydırıcılarla renk eşiği ayarlanır (ton alt/üst, doygunluk ve parlaklık alt sınırı).
    m tuşu maskeyi gösterir: top beyaz, geri kalan siyah olmalı.
  - TERMİNALE noktanın adını yaz (ör. N5) ve Enter'a bas: sonraki 30 kare çifti kaydedilir (JPG + CSV),
    sonunda ortalama mesafe ve modelin beklediği hata terminale yazılır. Aynı ad tekrar yazılırsa "tekrar"
    numarası artar; küçük harf büyüğe çevrilir (p3 = P3). Karelerin %80'inden azında ölçüm varsa deneme
    BAŞARISIZ sayılır: kayıtları silinmez, tekrar numarası eksi yazılır (-1, -2 ...), geçerli numara harcanmaz.
    Yani "ilk geçerli ölçüm" her zaman tekrar = 1'dir; analizde tekrar > 0 satırlar kullanılır.
    Yazmadan önce terminal penceresine tıkla (görüntü penceresi seçiliyken yazılan gitmez).
  - Epipolar denetim: R'deki leke, L'deki lekenin düşmesi gereken çizgiden 3 px'ten uzaksa iki kamera aynı
    şeyi görmüyordur; o kare mesafeye katılmaz (ham pikselleri yine kaydedilir).
  - q: çık.

Koordinatlar: üçgenleme L kamerasının merkezinde yapılır, sonra iki kamera merkezinin ORTASINA taşınır
(sahadaki (0, 0) referans noktası). "mesafe" = o noktadan topun merkezine düz uzaklık; lazer okumasına
topun yarıçapı (33,5 mm) eklenip bununla karşılaştırılır. x sağa, y aşağı, z ileri (L kamerasının eksenleri).

Kayıt: <klasor>/kareler/<nokta>_d<deneme>_<i>_L.jpg ... (deneme: noktanın kaçıncı kaydı, başarısızlar
dahil) ve <klasor>/olcum.csv (kare başına satır, ham pikseller
dahil: kalibrasyon ya da tespit sonradan değişirse deney tekrarlanmadan yeniden hesaplanır), <klasor>/ozet.csv
(nokta başına satır). Her karede iki merkez tutulur: A = maske ağırlık merkezi (üçgenlemede bu kullanılır),
B = kontura oturtulan elips merkezi (karşılaştırma için).
"""
import argparse
import csv
import os
import queue
import re
import sys
import threading
import time
from datetime import datetime

from kamera import ac, yazi   # MSMF ayarları ve ortam değişkeni kamera.py'de
from kalibrasyon import yaml_oku

import cv2
import numpy as np

TOP_YARICAP_M = 0.0335
KARE_SAYISI = 30
MIN_GECERLI = 24          # karelerin en az %80'inde ölçüm yoksa deneme başarısız (nokta yeniden ölçülür)
MIN_ALAN_PX = 40          # 8 m'de top ~12 px çap -> ~110 px alan; bunun altı gürültü
MIN_YUVARLAKLIK = 0.6     # 4·π·alan / çevre²; daire = 1
MAX_EPIPOLAR_PX = 3.0     # R'deki leke, L'deki lekenin epipolar çizgisinden bu kadar uzaksa aynı top değildir
SIGMA_D_PX = 0.7          # hata modeli: kamera başına 0,5 px -> iki kamerada √2 · 0,5


# --------------------------------------------------------------------------- tespit

def top_bul(kare, esik):
    """Renk eşiğiyle topu bulur. (uA, vA, uB, vB, cap_px, maske) ya da (None..., maske).
    A = maske ağırlık merkezi (moments), B = kontura oturtulan elipsin merkezi."""
    hsv = cv2.cvtColor(kare, cv2.COLOR_BGR2HSV)
    maske = cv2.inRange(hsv, (esik["ton_alt"], esik["doy_alt"], esik["par_alt"]), (esik["ton_ust"], 255, 255))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    maske = cv2.morphologyEx(maske, cv2.MORPH_OPEN, ker)
    maske = cv2.morphologyEx(maske, cv2.MORPH_CLOSE, ker)
    konturlar, _ = cv2.findContours(maske, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    h, w = maske.shape
    en_iyi = None
    for c in konturlar:
        alan = cv2.contourArea(c)
        if alan < MIN_ALAN_PX:
            continue
        cevre = cv2.arcLength(c, True)
        if cevre == 0 or 4 * np.pi * alan / cevre ** 2 < MIN_YUVARLAKLIK:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        if x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1:
            continue                      # kenara değen top: merkezi yanlış çıkar, alınmaz
        if en_iyi is None or alan > cv2.contourArea(en_iyi):
            en_iyi = c
    if en_iyi is None:
        return None, None, None, None, None, maske
    # A: lekenin kendi pikselleri üzerinden moment (kontur içi dolu maske)
    dolu = np.zeros_like(maske)
    cv2.drawContours(dolu, [en_iyi], -1, 255, -1)
    m = cv2.moments(dolu, binaryImage=True)
    uA, vA = m["m10"] / m["m00"], m["m01"] / m["m00"]
    uB = vB = float("nan")
    if len(en_iyi) >= 5:
        (uB, vB), _, _ = cv2.fitEllipse(en_iyi)
    cap = 2 * np.sqrt(m["m00"] / np.pi)
    return uA, vA, uB, vB, cap, maske


# --------------------------------------------------------------------------- üçgenleme

class Stereo:
    def __init__(self, yol):
        if os.path.isdir(yol):
            yol = os.path.join(yol, "stereo.yaml")
        self.yol = yol
        s = yaml_oku(yol, "K1", "D1", "K2", "D2", "R", "T", "E", "genislik", "yukseklik", "baz_mm")
        self.K1, self.D1, self.K2, self.D2 = s["K1"], s["D1"], s["K2"], s["D2"]
        self.R, self.T, self.E = s["R"], s["T"].reshape(3, 1), s["E"]
        self.f = float(self.K1[0, 0] + self.K2[0, 0]) / 2
        self.boyut = (int(s["genislik"]), int(s["yukseklik"]))
        self.baz_m = s["baz_mm"] / 1000
        self.P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
        self.P2 = np.hstack([self.R, self.T])
        # R kamerasının merkezi L çerçevesinde: C_R = -Rᵀ T. Referans = iki merkezin ortası.
        self.orta = (-self.R.T @ self.T).ravel() / 2

    def ucgenle(self, uL, vL, uR, vR):
        """Piksel -> L çerçevesinde nokta (m) -> ortaya taşınmış (x, y, z), mesafe (m) ve epipolar uzaklık (px).
        Epipolar uzaklık: R'deki leke, L'deki lekenin R görüntüsünde düşmesi gereken çizgiden kaç piksel uzakta.
        İki leke aynı top ise ~1 px'in altında; büyükse eşleşme yanlış (ör. R'de başka bir sarı şey)."""
        nL = cv2.undistortPoints(np.array([[[uL, vL]]], np.float64), self.K1, self.D1).reshape(2)
        nR = cv2.undistortPoints(np.array([[[uR, vR]]], np.float64), self.K2, self.D2).reshape(2)
        cizgi = self.E @ np.array([nL[0], nL[1], 1.0])
        epi = abs(cizgi @ np.array([nR[0], nR[1], 1.0])) / np.hypot(cizgi[0], cizgi[1]) * self.K2[0, 0]
        X = cv2.triangulatePoints(self.P1, self.P2, nL.reshape(2, 1), nR.reshape(2, 1))
        X = (X[:3] / X[3]).ravel() / 1000          # mm -> m (kalibrasyon kare boyu mm)
        p = X - self.orta / 1000
        return p, float(np.linalg.norm(p)), float(epi)

    def beklenen_cm(self, z_m):
        """Hata modeli: σZ ≈ Z² σd / (f B), gerçek f ve B ile."""
        return 100 * z_m ** 2 * SIGMA_D_PX / (self.f * self.baz_m)


# --------------------------------------------------------------------------- arayüz

def esik_penceresi(baslangic):
    cv2.namedWindow("Esik", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Esik", 420, 200)
    for ad, ust in (("ton_alt", 179), ("ton_ust", 179), ("doy_alt", 255), ("par_alt", 255)):
        cv2.createTrackbar(ad, "Esik", baslangic[ad], ust, lambda v: None)


def esik_oku():
    return {ad: cv2.getTrackbarPos(ad, "Esik") for ad in ("ton_alt", "ton_ust", "doy_alt", "par_alt")}


def girdi_dinle(kuyruk):
    """Terminal satırlarını ayrı thread'de okur; pencere döngüsü takılmasın."""
    for satir in sys.stdin:
        kuyruk.put(satir.strip())


def onceki_kayitlar(klasor):
    """Klasörde önceden ölçülen noktalar: (son geçerli tekrar, son başarısız tekrar, son deneme) sözlükleri."""
    gecerli, basarisiz, deneme = {}, {}, {}
    ozet = os.path.join(klasor, "ozet.csv")
    if os.path.exists(ozet):
        with open(ozet, encoding="utf-8") as g:
            for r in csv.DictReader(g):
                ad, t = r["nokta"].upper(), int(r["tekrar"])
                if t > 0:
                    gecerli[ad] = max(gecerli.get(ad, 0), t)
                else:
                    basarisiz[ad] = min(basarisiz.get(ad, 0), t)
    # Deneme numarası dosyalardan okunur: yarıda kesilen kaydın fotoğraflarının üstüne de yazılmaz.
    for n in os.listdir(os.path.join(klasor, "kareler")):
        m = re.fullmatch(r"(.+)_d(\d+)_\d+_[LR]\.jpg", n)
        if m:
            ad = m[1].upper()
            deneme[ad] = max(deneme.get(ad, 0), int(m[2]))
    return gecerli, basarisiz, deneme


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kameralar", nargs=2, type=int, default=[0, 1], metavar=("L", "R"))
    ap.add_argument("--pozlama", type=int, required=True)
    ap.add_argument("--stereo", required=True, help="stereo.yaml ya da onun klasörü")
    ap.add_argument("--klasor", default=os.path.join("kayit", "olcum"))
    ap.add_argument("--ton", nargs=2, type=int, default=[25, 45], help="HSV ton aralığı (OpenCV 0-179)")
    ap.add_argument("--doygunluk", type=int, default=80)
    ap.add_argument("--parlaklik", type=int, default=50)
    a = ap.parse_args()

    st = Stereo(a.stereo)
    print(f"Stereo: {st.yol}  (baz {100 * st.baz_m:.2f} cm)")
    os.makedirs(os.path.join(a.klasor, "kareler"), exist_ok=True)
    oturum = datetime.now().strftime("%Y%m%d_%H%M%S")

    csv_yolu, ozet_yolu = os.path.join(a.klasor, "olcum.csv"), os.path.join(a.klasor, "ozet.csv")
    yeni, yeni_ozet = not os.path.exists(csv_yolu), not os.path.exists(ozet_yolu)
    f, fo = open(csv_yolu, "a", newline="", encoding="utf-8"), open(ozet_yolu, "a", newline="", encoding="utf-8")
    yaz, yaz_ozet = csv.writer(f), csv.writer(fo)
    if yeni:
        yaz.writerow(["oturum", "baz_m", "kalibrasyon_dosyasi", "nokta", "tekrar", "i", "kare_no_L", "kare_no_R",
                      "pos_L_ms", "pos_R_ms", "t_L_s", "t_R_s", "uL_A", "vL_A", "uR_A", "vR_A", "uL_B", "vL_B",
                      "uR_B", "vR_B", "cap_L_px", "cap_R_px", "epipolar_px", "x_m", "y_m", "z_m", "mesafe_m", "pozlama",
                      "ton_alt", "ton_ust", "doy_alt", "par_alt", "dosya_L", "dosya_R"])
    if yeni_ozet:
        yaz_ozet.writerow(["oturum", "nokta", "tekrar", "bulunan", "x_m", "y_m", "z_m", "mesafe_m",
                           "std_mesafe_cm", "std_z_cm", "beklenen_cm", "zaman"])
    gecerli, basarisiz, denemeler = onceki_kayitlar(a.klasor)

    def kaydi_bitir(k):
        """Denemenin geçerli olup olmadığına karar verir, tekrar numarasını verir, satırları CSV'lere yazar."""
        ad, s = k["nokta"], np.array(k["sonuclar"])
        tamam = len(s) >= MIN_GECERLI
        if tamam:
            gecerli[ad] = tekrar = gecerli.get(ad, 0) + 1
        else:
            basarisiz[ad] = tekrar = basarisiz.get(ad, 0) - 1
        for satir in k["satirlar"]:
            satir[4] = tekrar
            yaz.writerow(satir)
        f.flush()
        degerler = [""] * 7
        if len(s) >= 2:
            x, y, z, d = s.mean(axis=0)
            sd, sz = 100 * s[:, 3].std(ddof=1), 100 * s[:, 2].std(ddof=1)
            bek = st.beklenen_cm(z)
            degerler = [f"{x:.5f}", f"{y:.5f}", f"{z:.5f}", f"{d:.5f}", f"{sd:.3f}", f"{sz:.3f}", f"{bek:.3f}"]
        if tamam:
            print(f"{ad} (tekrar {tekrar}): MESAFE {d:.3f} m   beklenen hata ±{bek:.1f} cm\n"
                  f"    x {x:+.3f}, y {y:+.3f}, z {z:.3f} m; kareler arası std {sd:.2f} cm; "
                  f"top {len(s)}/{KARE_SAYISI} karede ölçüldü")
        else:
            print(f"{ad}: BAŞARISIZ, yalnız {len(s)}/{KARE_SAYISI} karede ölçüm var (en az {MIN_GECERLI} gerekli). "
                  "Top bulunmadı ya da epipolar denetimden geçmedi.\n"
                  f"    Kayıt tekrar {tekrar} olarak saklandı. Eşiği kontrol et, aynı adı yeniden yaz.")
        yaz_ozet.writerow([oturum, ad, tekrar, len(s), *degerler, datetime.now().isoformat(timespec="seconds")])
        fo.flush()

    L, R = ac(a.kameralar, ["L", "R"], a.pozlama)
    for kam in (L, R):
        b = (int(kam.ayarlar()["genislik"]), int(kam.ayarlar()["yukseklik"]))
        if b != st.boyut:
            raise SystemExit(f"Kamera {kam.etiket} {b}, kalibrasyon {st.boyut}: çözünürlük aynı olmalı.")
    esik_penceresi({"ton_alt": a.ton[0], "ton_ust": a.ton[1], "doy_alt": a.doygunluk, "par_alt": a.parlaklik})
    kuyruk = queue.Queue()
    threading.Thread(target=girdi_dinle, args=(kuyruk,), daemon=True).start()
    print("Hazır. Terminale nokta adını yaz + Enter (ör. K, N5, N1-1). Pencerede m: maske, q: çık.")

    kayit = None            # {"nokta", "deneme", "i", "sonuclar", "satirlar"}
    son_L = -1
    maske_goster = False
    try:
        while True:
            kL, nL, pL, tL = L.son()
            kR, nR, pR, tR = R.son()
            if nL == son_L:                   # L'de yeni kare yoksa bekle (çiftler L'nin hızında)
                if cv2.waitKey(2) & 0xFF == ord("q"):
                    break
                continue
            son_L = nL
            esik = esik_oku()
            uLA, vLA, uLB, vLB, capL, mL = top_bul(kL, esik)
            uRA, vRA, uRB, vRB, capR, mR = top_bul(kR, esik)
            p, mesafe, epi = None, None, None
            if uLA is not None and uRA is not None:
                p, mesafe, epi = st.ucgenle(uLA, vLA, uRA, vRA)
                if epi > MAX_EPIPOLAR_PX:     # iki leke aynı top değil: ölçüm sayılmaz (ham pikseller yine kaydedilir)
                    p, mesafe = None, None

            # Yeni nokta isteği
            try:
                ad = kuyruk.get_nowait().upper()      # p3 ile P3 aynı nokta
                if ad and kayit is None:
                    denemeler[ad] = denemeler.get(ad, 0) + 1
                    kayit = {"nokta": ad, "deneme": denemeler[ad], "i": 0, "sonuclar": [], "satirlar": []}
                    print(f"{ad} (deneme {denemeler[ad]}): {KARE_SAYISI} kare kaydediliyor...")
                elif ad:
                    print("Önceki kayıt bitmeden yeni ad alınmadı.")
            except queue.Empty:
                pass

            if kayit is not None:
                k = kayit
                taban = f"{k['nokta']}_d{k['deneme']}_{k['i']:02d}"
                dL, dR = f"{taban}_L.jpg", f"{taban}_R.jpg"
                cv2.imwrite(os.path.join(a.klasor, "kareler", dL), kL, [cv2.IMWRITE_JPEG_QUALITY, 95])
                cv2.imwrite(os.path.join(a.klasor, "kareler", dR), kR, [cv2.IMWRITE_JPEG_QUALITY, 95])
                bos = lambda x: "" if x is None or x != x else f"{x:.3f}"
                k["satirlar"].append([oturum, f"{st.baz_m:.4f}", st.yol, k["nokta"], None, k["i"], nL, nR,
                              f"{pL:.3f}", f"{pR:.3f}", f"{tL:.4f}", f"{tR:.4f}",
                              bos(uLA), bos(vLA), bos(uRA), bos(vRA), bos(uLB), bos(vLB), bos(uRB), bos(vRB),
                              bos(capL), bos(capR), bos(epi),
                              *(("", "", "") if p is None else (f"{v:.5f}" for v in p)), bos(mesafe),
                              L.pozlama, esik["ton_alt"], esik["ton_ust"], esik["doy_alt"], esik["par_alt"], dL, dR])
                if p is not None:
                    k["sonuclar"].append((*p, mesafe))
                k["i"] += 1
                if k["i"] >= KARE_SAYISI:
                    kaydi_bitir(k)
                    kayit = None

            # Görüntü
            if maske_goster:
                gor = [cv2.cvtColor(cv2.resize(m, (640, 360)), cv2.COLOR_GRAY2BGR) for m in (mL, mR)]
            else:
                gor = [cv2.resize(k_, (640, 360)) for k_ in (kL, kR)]
            for img, u, v, cap, et, kam in ((gor[0], uLA, vLA, capL, "L", L), (gor[1], uRA, vRA, capR, "R", R)):
                yazi(img, f"{et}  dusen {kam.dusen}  pozlama {kam.pozlama}", (10, 25), (0, 255, 255))
                if u is not None:
                    cv2.circle(img, (int(u / 2), int(v / 2)), max(4, int(cap / 4)), (0, 255, 0), 2)
                    yazi(img, f"top ({u:.1f}, {v:.1f})  cap {cap:.0f} px", (10, 50), (0, 255, 0))
                else:
                    yazi(img, "top yok", (10, 50), (0, 0, 255))
            alt = np.zeros((50, 1280, 3), np.uint8)
            if mesafe is not None:
                yazi(alt, f"MESAFE {mesafe:.3f} m   x {p[0]:+.3f}  y {p[1]:+.3f}  z {p[2]:.3f} m   epipolar {epi:.1f} px",
                     (10, 32), (0, 255, 0))
            elif epi is not None:
                yazi(alt, f"eslesme yanlis: epipolar {epi:.1f} px > {MAX_EPIPOLAR_PX:.0f} (iki kamera ayni topu "
                          "gormuyor)", (10, 32), (0, 0, 255))
            else:
                yazi(alt, "mesafe yok (top iki kamerada da bulunmali)", (10, 32), (0, 0, 255))
            if kayit is not None:
                yazi(alt, f"KAYIT {kayit['nokta']} {kayit['i']}/{KARE_SAYISI}", (900, 32), (0, 165, 255))
            cv2.imshow("BEY-STAR olcum", np.vstack([np.hstack(gor), alt]))

            tus = cv2.waitKey(1) & 0xFF
            if tus == ord("q"):
                break
            elif tus == ord("m"):
                maske_goster = not maske_goster
    finally:
        if kayit is not None and kayit["satirlar"]:   # kayıt sürerken çıkıldı: eldeki kareler başarısız deneme olarak
            kaydi_bitir(kayit)
        f.close()
        fo.close()
        L.kapat()
        R.kapat()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
