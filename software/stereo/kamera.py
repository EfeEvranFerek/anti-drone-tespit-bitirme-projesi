"""BEY-STAR · prova (Aşama 0) · 1. parça: iki C270'i aç, yan yana göster, kare çifti kaydet.

Bu dosya sonraki parçaların (kalibrasyon, top tespiti, üçgenleme) kamera katmanı. Tek başına
çalıştırınca canlı önizleme açar; kurulumda L/R kontrolü ve kalibrasyon fotoğrafları için kullanılır.

Kurulum:
  pip install opencv-python numpy

Kullanım (iki C270 dizüstünün AYRI USB portlarına takılı, hub yok):
  python kamera.py                       # kamera 0 = L, kamera 1 = R
  python kamera.py --kameralar 1 0       # yer değiştirmiş çıktıysa
  python kamera.py --pozlama -7 --klasor kayit/ic_L
  python kamera.py --kameralar 0 --etiket L --klasor kayit/ic_L   # tek kamera (iç kalibrasyon)
  python kamera.py --pozlama -2 --klasor kayit/ic --tahta 9 6    # kalibrasyon çekimi: tahta canlı aranır
  python kamera.py --pozlama 0 --klasor kayit/stereo --tahta 10 7 --oto 10   # tuşsuz: tahta 1 s durunca çeker, 10'da durur

Tuşlar (önizleme penceresi seçiliyken):
  s      kare çifti kaydet (iki tam çözünürlüklü PNG + zaman satırı)
  x      L ile R'yi yer değiştir (görüntüde sol kamera solda görünmüyorsa)
  + / -  pozlamayı bir adım uzat / kısalt
  q      çık

Ayarlar (23 Ekim ön testi, experiments/c270_on_test): MSMF + donanım dönüşümleri kapalı, MJPG,
1280x720, 30 fps. DirectShow 720p'de 7,5 fps veriyor, kullanılmaz. MSMF'de pozlamanın geri okunan
değeri hep -6 görünür; ayar yine de etkilidir (görüntü parlaklığından anlaşılır).
"""
import argparse
import csv
import os
import sys
import threading
import time
from datetime import datetime

# cv2'den ÖNCE: yoksa MSMF açılışı dakikalarca takılabiliyor.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import cv2
import numpy as np

try:
    import winsound
except ImportError:      # Windows dışında ses yok, çekim yine çalışır
    winsound = None

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

GENISLIK, YUKSEKLIK, FPS = 1280, 720, 30

# Otomatik çekim (--oto): kameralar eşzamanlı değil (en çok ~17 ms fark), o yüzden tahta durmadan çekilmez.
OTO_SURE_S = 1.0         # tahta bu kadar süre
OTO_OYNAMA_PX = 6.0      # hiçbir köşesi bundan fazla oynamadan durmalı (elde titreme payı)
OTO_YENI_POZ_PX = 35.0   # son çekilenden en az bir köşe bu kadar uzaktaysa yeni poz sayılır


class Kamera:
    """Bir C270'i kendi thread'inde okur; her zaman en son kareyi ve damgalarını tutar."""

    def __init__(self, indeks, etiket, pozlama):
        self.indeks, self.etiket = indeks, etiket
        self.cap = cv2.VideoCapture(indeks, cv2.CAP_MSMF)
        if not self.cap.isOpened():
            raise RuntimeError(f"Kamera {indeks} açılamadı (takılı mı, başka program kullanıyor mu?)")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, GENISLIK)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, YUKSEKLIK)
        self.cap.set(cv2.CAP_PROP_FPS, FPS)
        # Otomatik pozlama ve beyaz dengesi kapalı: deney boyunca görüntü kendiliğinden değişmesin.
        # MSMF'de "elle" değeri sürücüye göre değişiyor; ön testteki sırayla denenir.
        for a in (1, 0.25, 0):
            if self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, a):
                break
        self.cap.set(cv2.CAP_PROP_AUTO_WB, 0)
        self.pozlama = pozlama
        self.cap.set(cv2.CAP_PROP_EXPOSURE, pozlama)

        self.kilit = threading.Lock()
        self.kare = None
        self.kare_no = -1          # bu kameranın kendi sayacı
        self.pos_ms = float("nan")  # kameranın kare zamanı (POS_MSEC), düşen kareleri de sayar
        self.t_s = float("nan")     # karenin dizüstüne geliş anı (perf_counter)
        self.okunamayan = 0
        self.dusen = 0              # kameranın kendi saatine göre atlanan kare sayısı
        self.kesinti = 0            # kameranın saatinde 1 s'den büyük sıçrama sayısı
        self._calis = True
        self._thread = threading.Thread(target=self._oku, daemon=True)
        self._thread.start()

    def _oku(self):
        while self._calis:
            ok, kare = self.cap.read()
            t = time.perf_counter()
            if not ok:
                self.okunamayan += 1
                continue
            pos = self.cap.get(cv2.CAP_PROP_POS_MSEC)
            # Düşen kare ARDIŞIK iki kare arasından sayılır (burada, okuma thread'inde). Önizleme
            # döngüsünde saymak, önizlemenin yavaşlığından kaçırdığı kareleri de düşen sayar.
            if self.pos_ms == self.pos_ms and pos > self.pos_ms:   # ilk kare değilse (nan != nan)
                fark = pos - self.pos_ms
                if fark > 1000:
                    # 1 s'den büyük sıçrama düşen kare değil, kameranın saatinin atlaması (3 Kasım sınıfta
                    # 30 fps sürerken sayaç bir anda ~11000 arttı). Ayrı sayılır.
                    self.kesinti += 1
                else:
                    self.dusen += max(0, round(fark / (1000 / FPS)) - 1)
            with self.kilit:
                self.kare, self.pos_ms, self.t_s = kare, pos, t
                self.kare_no += 1

    def son(self):
        """(kare, kare_no, pos_ms, t_s); kare henüz gelmediyse kare None."""
        with self.kilit:
            return self.kare, self.kare_no, self.pos_ms, self.t_s

    def pozlama_ayarla(self, deger):
        self.pozlama = deger
        self.cap.set(cv2.CAP_PROP_EXPOSURE, deger)

    def ayarlar(self):
        """Oturum kaydına yazılacak sürücü ayarları."""
        c = self.cap
        return {
            "etiket": self.etiket, "indeks": self.indeks,
            "genislik": c.get(cv2.CAP_PROP_FRAME_WIDTH), "yukseklik": c.get(cv2.CAP_PROP_FRAME_HEIGHT),
            "fps_ayar": c.get(cv2.CAP_PROP_FPS), "pozlama_yazilan": self.pozlama,
            "pozlama_okunan": c.get(cv2.CAP_PROP_EXPOSURE), "oto_pozlama": c.get(cv2.CAP_PROP_AUTO_EXPOSURE),
            "kazanc": c.get(cv2.CAP_PROP_GAIN), "oto_beyaz": c.get(cv2.CAP_PROP_AUTO_WB),
        }

    def kapat(self):
        self._calis = False
        self._thread.join(timeout=1.0)
        self.cap.release()


def ac(indeksler, etiketler, pozlama):
    """Bir ya da iki kamera açar. Tek kamera: iç kalibrasyon ve ayar denemesi için."""
    kameralar = [Kamera(i, e, pozlama) for i, e in zip(indeksler, etiketler)]
    # İlk kareler gelene kadar bekle (MSMF açılışı ~0,2 s, ilk kareler biraz sürebilir).
    t0 = time.perf_counter()
    while any(k.son()[0] is None for k in kameralar) and time.perf_counter() - t0 < 5:
        time.sleep(0.05)
    gelmeyen = [k.indeks for k in kameralar if k.son()[0] is None]
    if gelmeyen:
        for k in kameralar:
            k.kapat()
        raise RuntimeError(f"5 s içinde kamera {gelmeyen} kare vermedi.")
    return kameralar


# --------------------------------------------------------------------------- önizleme

def yazi(img, metin, xy, renk=(255, 255, 255)):
    cv2.putText(img, metin, xy, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, metin, xy, cv2.FONT_HERSHEY_SIMPLEX, 0.6, renk, 1, cv2.LINE_AA)


class FpsSayaci:
    """Son ~2 saniyede gelen kare sayısından fps; kare_no atlarsa düşen kare değil, yalnız
    önizlemenin kaçırdığı karedir. Düşen kareyi POS_MSEC aralığı gösterir (~33 ms'nin katı)."""

    def __init__(self):
        self.gecmis = []

    def guncelle(self, kare_no, t):
        self.gecmis.append((kare_no, t))
        while self.gecmis and t - self.gecmis[0][1] > 2.0:
            self.gecmis.pop(0)
        if len(self.gecmis) < 2:
            return float("nan")
        (n0, t0), (n1, t1) = self.gecmis[0], self.gecmis[-1]
        return (n1 - n0) / max(t1 - t0, 1e-6)


def tahta_ara(kare, kose):
    """Önizleme için tahta arama: iç köşeler (tam çözünürlük pikseli) ya da None. Yarı çözünürlükte, kalibrasyonla
    aynı SB yöntemiyle aranır; yalnız "bu fotoğraf işe yarar mı" göstergesi."""
    gri = cv2.cvtColor(cv2.resize(kare, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    ok, k = cv2.findChessboardCornersSB(gri, tuple(kose), flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
    return k.reshape(-1, 1, 2) * 2 if ok else None


class TahtaArayici:
    """Tahtayı ayrı thread'de arar: arama bir kareden uzun sürse de önizleme takılmaz (3 Kasım sınıfta ana
    döngüde tam çözünürlükte aramak önizlemeyi kasıyordu)."""

    def __init__(self, kam, kose):
        self.kam, self.kose = kam, kose
        self.sonuc, self.sure_ms = None, float("nan")
        self.gecmis = []          # (karenin geliş anı, köşeler); tahta kaybolunca boşalır
        threading.Thread(target=self._calis, daemon=True).start()

    def _calis(self):
        while self.kam._calis:
            kare, _, _, t_kare = self.kam.son()
            t = time.perf_counter()
            self.sonuc = tahta_ara(kare, self.kose)
            # Yeni liste atanır (yerinde değiştirilmez): önizleme thread'i yarım liste görmesin
            self.gecmis = ([] if self.sonuc is None else
                           [g for g in self.gecmis if t_kare - g[0] <= 2 * OTO_SURE_S] + [(t_kare, self.sonuc)])
            self.sure_ms = 1000 * (time.perf_counter() - t)
            time.sleep(0.05)


def sonraki_cift(klasor):
    """Yeni çiftin numarası: klasördeki ve ciftler.csv'deki en büyük numara + 1. Dosya SAYISI kullanılmaz: aradan
    çift silinince sayı küçülür ve yeni fotoğraf var olan bir çiftin üstüne yazılırdı."""
    nolar = [-1]
    for n in os.listdir(klasor):
        bas = n.split("_")[0]
        if n.lower().endswith(("_l.png", "_r.png")) and bas.isdigit():
            nolar.append(int(bas))
    csv_yolu = os.path.join(klasor, "ciftler.csv")
    if os.path.exists(csv_yolu):
        with open(csv_yolu, encoding="utf-8") as g:
            nolar += [int(r["cift"]) for r in csv.DictReader(g) if (r["cift"] or "").isdigit()]
    return max(nolar) + 1


def duruyor(gecmis, simdi):
    """Tahta son OTO_SURE_S boyunca kesintisiz görünüp yerinde durduysa son köşeleri, yoksa None."""
    if not gecmis or simdi - gecmis[-1][0] > 0.6:              # son arama bayat
        return None
    pencere = [g for g in gecmis if gecmis[-1][0] - g[0] <= OTO_SURE_S]
    if len(pencere) < 3 or len(pencere) == len(gecmis):        # pencereden önce de görünüyor olmalı (süre doldu mu)
        return None
    k = np.array([g[1] for g in pencere])
    return pencere[-1][1] if np.ptp(k, axis=0).max() <= OTO_OYNAMA_PX else None


def kalibrasyona_uygun(kare, kose):
    """Kalibrasyonun kendi araması (tam çözünürlük, kalibrasyon.kose_bul ile aynı bayraklar). Önizlemedeki yarı
    çözünürlüklü arama daha gevşek: 23 Aralık'ta "tahta VAR" denen 16 çiftin 6'sı kalibrasyonda bulunamadı."""
    gri = cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY)
    return cv2.findChessboardCornersSB(gri, tuple(kose),
                                       flags=cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_ACCURACY)[0]


def bip(frekans, ms):
    if winsound:
        threading.Thread(target=winsound.Beep, args=(frekans, ms), daemon=True).start()


def onizleme(kameralar, klasor, kose=None, oto=0):
    """Bir ya da iki kamerayı yan yana gösterir; s ile o anki kareleri kaydeder. kose verilirse satranç tahtası
    aranır: bulunduğu görüntüde köşeler çizilir ve 'tahta VAR' yazar (iç kalibrasyonda ilgili kamerada, stereo
    kalibrasyonda İKİ kamerada da VAR görmeden s'ye basma)."""
    os.makedirs(klasor, exist_ok=True)
    csv_yolu = os.path.join(klasor, "ciftler.csv")
    yeni = not os.path.exists(csv_yolu)
    f = open(csv_yolu, "a", newline="", encoding="utf-8")
    yaz = csv.writer(f)
    if yeni:
        # Tek kamerada R sütunları boş kalır; kalibrasyon betiği iki durumu da aynı dosyadan okur.
        yaz.writerow(["cift", "dosya_L", "dosya_R", "kare_no_L", "kare_no_R", "pos_L_ms", "pos_R_ms",
                      "t_L_s", "t_R_s", "pozlama", "kamera_L", "kamera_R"])
    cift = sonraki_cift(klasor)       # sıradaki numara
    kayitli = 0                       # bu açılışta kaydedilen
    fps = [FpsSayaci() for _ in kameralar]
    arayicilar = {id(k): TahtaArayici(k, kose) for k in kameralar} if kose else {}

    sonraki_deneme = 0.0
    son_poz = None                    # otomatik çekimde en son kaydedilen köşeler (kamera sırasıyla)
    if oto:
        print(f"OTOMATİK ÇEKİM: tahta görünüp ~{OTO_SURE_S:.0f} s durunca kaydeder (kısa bip); {oto} kayıtta uzun bip.")
    print("Önizleme açık. s: kaydet · x: L/R değiştir · +/-: pozlama · q: çık")
    while True:
        son = [k.son() for k in kameralar]          # (kare, kare_no, pos_ms, t_s)
        kucuk = []
        for i, (kam, (kare, no, pos, t)) in enumerate(zip(kameralar, son)):
            hiz = fps[i].guncelle(no, t)
            img = cv2.resize(kare, (640, 360))
            # Parlaklık (0-255, gri ortalama): kalibrasyon ve tespit için ~60-150 iyi
            parlak = cv2.cvtColor(img[::4, ::4], cv2.COLOR_BGR2GRAY).mean()
            yazi(img, f"{kam.etiket}  (kamera {kam.indeks})", (10, 25), (0, 255, 255))
            yazi(img, f"{hiz:4.1f} fps  dusen {kam.dusen}  sicrama {kam.kesinti}  pozlama {kam.pozlama}", (10, 50))
            yazi(img, f"parlaklik {parlak:5.1f}", (10, 75),
                 (0, 255, 0) if 60 <= parlak <= 150 else (0, 0, 255))
            cv2.line(img, (320, 0), (320, 360), (0, 255, 0), 1)   # orta çizgi: kaba hizalama için
            cv2.line(img, (0, 180), (640, 180), (0, 255, 0), 1)
            if kose:
                ar = arayicilar[id(kam)]
                if ar.sonuc is not None:
                    cv2.drawChessboardCorners(img, tuple(kose), (ar.sonuc / 2).astype(np.float32), True)
                    yazi(img, f"tahta VAR  ({ar.sure_ms:.0f} ms)", (10, 100), (0, 255, 0))
                else:
                    yazi(img, f"tahta yok  ({ar.sure_ms:.0f} ms)", (10, 100), (0, 0, 255))
            kucuk.append(img)
        yazi(kucuk[0], f"bu oturumda: {kayitli}  siradaki no: {cift}", (10, 345))
        cek = False
        if oto and kayitli < oto:
            pozlar = [duruyor(arayicilar[id(k)].gecmis, time.perf_counter()) for k in kameralar]
            if all(p is not None for p in pozlar):
                cek = son_poz is None or any(np.linalg.norm(p - q, axis=2).max() >= OTO_YENI_POZ_PX
                                             for p, q in zip(pozlar, son_poz))
                if not cek:
                    yazi(kucuk[0], "CEKILDI, yeni poz ver", (10, 320), (0, 165, 255))
                elif time.perf_counter() < sonraki_deneme:
                    cek = False
                elif not all(kalibrasyona_uygun(s_[0], kose) for s_ in son):
                    cek, sonraki_deneme = False, time.perf_counter() + 0.5
                    print("Tahta durdu ama tam çözünürlükte bulunamadı, kaydedilmedi: biraz yaklaş ya da düzelt.")
        elif oto:
            yazi(kucuk[0], "HEDEF TAMAM, q ile cik", (10, 320), (0, 255, 0))
        cv2.imshow("BEY-STAR prova", np.hstack(kucuk))

        tus = cv2.waitKey(15) & 0xFF
        if tus == ord("q"):
            break
        elif tus == ord("x") and len(kameralar) == 2:
            kameralar.reverse()
            kameralar[0].etiket, kameralar[1].etiket = "L", "R"
            fps = [FpsSayaci(), FpsSayaci()]
            print(f"Yer değişti: L = kamera {kameralar[0].indeks}, R = kamera {kameralar[1].indeks}")
        elif tus in (ord("+"), ord("=")):
            for k in kameralar:
                k.pozlama_ayarla(k.pozlama + 1)
        elif tus == ord("-"):
            for k in kameralar:
                k.pozlama_ayarla(k.pozlama - 1)
        elif tus == ord("s") or cek:
            satir = {"dosya": [], "no": [], "pos": [], "t": [], "indeks": []}
            for kam, (kare, no, pos, t) in zip(kameralar, son):
                ad = f"{cift:03d}_{kam.etiket}.png"
                cv2.imwrite(os.path.join(klasor, ad), kare)
                satir["dosya"].append(ad)
                satir["no"].append(no)
                satir["pos"].append(f"{pos:.3f}")
                satir["t"].append(f"{t:.4f}")
                satir["indeks"].append(kam.indeks)
            # Tek kamerada ikinci sütunlar boş
            for v in satir.values():
                v.extend([""] * (2 - len(v)))
            yaz.writerow([cift, *satir["dosya"], *satir["no"], *satir["pos"], *satir["t"],
                          kameralar[0].pozlama, *satir["indeks"]])
            f.flush()
            ek = ""
            if len(kameralar) == 2:
                ek = f" (L-R geliş farkı {1000 * (son[0][3] - son[1][3]):+.1f} ms)"
            print(f"Kayıt {cift}{ek}")
            cift += 1
            kayitli += 1
            if cek:
                son_poz = pozlar
            if oto:
                bip(1000 if kayitli < oto else 1500, 250 if kayitli < oto else 1200)

    f.close()
    return kameralar


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kameralar", nargs="+", type=int, default=[0, 1],
                    help="iki indeks (L R) ya da tek indeks (tek kamera)")
    ap.add_argument("--etiket", default="L", choices=["L", "R"],
                    help="tek kamerada bu kameranın etiketi (üstündeki çıkartmayla aynı olmalı)")
    ap.add_argument("--pozlama", type=int, default=-6, help="MSMF pozlama değeri (ön testte -6/-7 iyiydi)")
    ap.add_argument("--klasor", default=os.path.join("kayit", datetime.now().strftime("%Y%m%d_%H%M%S")))
    ap.add_argument("--tahta", nargs=2, type=int, metavar=("YATAY", "DIKEY"),
                    help="satranç tahtasının iç köşe sayısı: verilirse önizlemede tahta aranır (kalibrasyon çekimi)")
    ap.add_argument("--oto", type=int, default=0, metavar="ADET",
                    help="tahta durunca kendiliğinden kaydeder, ADET kayıtta durur (--tahta ile birlikte)")
    a = ap.parse_args()
    if a.oto and not a.tahta:
        ap.error("--oto için --tahta gerekli")
    if len(a.kameralar) not in (1, 2):
        ap.error("--kameralar bir ya da iki indeks alır")
    etiketler = [a.etiket] if len(a.kameralar) == 1 else ["L", "R"]

    kameralar = ac(a.kameralar, etiketler, a.pozlama)
    try:
        kameralar = onizleme(kameralar, a.klasor, a.tahta, a.oto)
        print("Son ayarlar:")
        for k in kameralar:
            print(" ", k.ayarlar())
    finally:
        for k in kameralar:
            k.kapat()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
