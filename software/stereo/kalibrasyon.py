"""BEY-STAR · prova · kalibrasyon: iç (her kamera) ve stereo (iki kamera birlikte).

Fotoğraflar kamera.py ile çekilir (`s` tuşu): klasörde 000_L.png, 000_R.png, 001_L.png ...

Kullanım (software/stereo klasöründe):
  python kalibrasyon.py ic     --klasor kayit/ic     --kose 9 6 --kare 25.0
  python kalibrasyon.py stereo --klasor kayit/stereo --ic kayit/ic --kose 9 6 --kare 25.0 [--olculen-baz 100.4]

  python kalibrasyon.py tam    --klasor kayit/stereo_B100 --kose 10 7 --kare 30 --olculen-baz 100.0
      Önerilen (23 Aralık): iç + stereo kalibrasyon aynı çiftlerden, tahtanın dalgası da çözülerek. --ic gerekmez.
  python kalibrasyon.py kayma  --klasor kayit/bekleme [--nokta B]
      Bekleme testi: olcum.py ile aynı adla iki kez kaydedilen sabit topun görüntüdeki yeri ne kadar kaydı.

  --kose : satranç tahtasının İÇ köşe sayısı, yatay dikey (9x6 tahtada 10x7 kare vardır). Biri tek biri çift
           olsun (9x6 gibi): kare sayısı simetrikse tahtanın 180° dönüğü ayırt edilemez, L ile R'nin köşeleri ters
           eşleşebilir.
  --kare : bir karenin kenarı, mm (kumpasla ölçülen ortalama). Bütün uzunluklar bu birimden çıkar.

Çıktılar:
  ic     -> <klasor>/ic_L.yaml, ic_R.yaml   (K, bozulma katsayıları, hata). Kabul: hata < 0,5 px.
  stereo -> <klasor>/stereo.yaml            (iki kameranın iç parametreleri + R, T). Kabul: baz, ölçülenden ≤ %1 farklı.

İç kalibrasyonda tahtanın yalnız bir kamerada göründüğü fotoğraflar sorun değil: her kamera için tahtanın
bulunduğu fotoğraflar ayrı ayrı kullanılır. Stereo'da yalnız İKİ kamerada da bulunan çiftler kullanılır.
"""
import argparse
import csv
import glob
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import cv2
import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

KABUL_IC_PX = 0.5
KABUL_BAZ_ORAN = 0.01
# Stereo hata sınırı: büyük RMS kalibrasyon kaynaklı sistematik hatayı büyütür ve epipolar uzaklıkları olcum.py'nin
# 3 px eşiğine yaklaştırır (kareler toplu reddedilir). 3 Kasım'daki bozuk kalibrasyon 2,4-2,6 px idi.
KABUL_STEREO_PX = 1.0


def tahta_noktalari(kose, kare_mm):
    """Tahtanın kendi düzlemindeki köşe koordinatları (mm), z = 0."""
    nx, ny = kose
    p = np.zeros((nx * ny, 3), np.float32)
    p[:, :2] = np.mgrid[0:nx, 0:ny].T.reshape(-1, 2) * kare_mm
    return p


def kose_bul(yol, kose):
    """Fotoğraftaki iç köşeler (piksel altı) ya da None. SB yöntemi bulanıklığa ve ışığa daha dayanıklı."""
    gri = cv2.imread(yol, cv2.IMREAD_GRAYSCALE)
    if gri is None:
        return None, None
    ok, k = cv2.findChessboardCornersSB(gri, tuple(kose), flags=cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_ACCURACY)
    if not ok:
        return None, gri.shape[::-1]
    return k.reshape(-1, 1, 2).astype(np.float32), gri.shape[::-1]   # SB (N, 2) döndürebiliyor


def yaml_yaz(yol, **alanlar):
    fs = cv2.FileStorage(yol, cv2.FILE_STORAGE_WRITE)
    for ad, deger in alanlar.items():
        if isinstance(deger, np.ndarray):
            fs.write(ad, deger)
        elif isinstance(deger, str):
            fs.write(ad, deger)
        else:
            fs.write(ad, float(deger))
    fs.release()


def yaml_oku(yol, *adlar):
    fs = cv2.FileStorage(yol, cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise FileNotFoundError(yol)
    sonuc = {}
    for ad in adlar:
        n = fs.getNode(ad)
        if n.empty():
            raise KeyError(f"{yol}: '{ad}' yok")
        sonuc[ad] = n.real() if (n.isReal() or n.isInt()) else (n.string() if n.isString() else n.mat())
    fs.release()
    return sonuc


# --------------------------------------------------------------------------- iç kalibrasyon

def ic_kalibrasyon(klasor, kose, kare_mm):
    obj = tahta_noktalari(kose, kare_mm)
    gecti = True
    for etiket in ("L", "R"):
        yollar = sorted(glob.glob(os.path.join(klasor, f"*_{etiket}.png")))
        if not yollar:
            print(f"\n[{etiket}] fotoğraf yok, atlandı.")
            continue
        noktalar, adlar, boyut = [], [], None
        for y in yollar:
            k, b = kose_bul(y, kose)
            boyut = boyut or b
            if k is not None:
                noktalar.append(k)
                adlar.append(os.path.basename(y))
        print(f"\n[{etiket}] {len(yollar)} fotoğraf, tahta {len(noktalar)} tanesinde bulundu.")
        if len(noktalar) < 10:
            print(f"[{etiket}] En az 10 fotoğraf gerekli (önerilen 25). Daha fazla çek.")
            gecti = False
            continue

        def kalibre(nok):
            # k3 sabit: C270 gibi dar açılı webcam'de üçüncü dereceli bükülme f ile çekişip f'i oynatıyor
            # (3 Kasım: k3 serbestken f 1263-1293 arası, sabitken bootstrap std %1,4)
            rms, K, D, rv, tv = cv2.calibrateCamera([obj] * len(nok), nok, boyut, None, None, flags=cv2.CALIB_FIX_K3)
            hata = []
            for k, r, t in zip(nok, rv, tv):
                p, _ = cv2.projectPoints(obj, r, t, K, D)
                hata.append(float(np.sqrt(np.mean(np.sum((p - k) ** 2, axis=2)))))
            return rms, K, D, rv, tv, np.array(hata)

        rms, K, D, rv, tv, hatalar = kalibre(noktalar)
        # Fotoğraf başına hata 1 px'i aşan fotoğraflar bir kez atılır (bulanık, kıpırdamış)
        sinir = 1.0
        kotu = hatalar > sinir
        if kotu.any():
            print(f"[{etiket}] {int(kotu.sum())} fotoğraf {sinir:.2f} px'ten kötü, atıldı: "
                  + ", ".join(a for a, k_ in zip(adlar, kotu) if k_))
            noktalar = [n for n, k_ in zip(noktalar, kotu) if not k_]
            adlar = [a for a, k_ in zip(adlar, kotu) if not k_]
            rms, K, D, rv, tv, hatalar = kalibre(noktalar)
        sira = np.argsort(hatalar)[::-1]

        print(f"[{etiket}] Hata (reprojection RMS): {rms:.3f} px  ->  {'GEÇTİ' if rms < KABUL_IC_PX else 'GEÇMEDİ'} "
              f"(kabul < {KABUL_IC_PX} px)")
        print(f"[{etiket}] f = {K[0, 0]:.1f} / {K[1, 1]:.1f} px, merkez = ({K[0, 2]:.1f}, {K[1, 2]:.1f}) px, "
              f"görüntü {boyut[0]}x{boyut[1]}")
        print(f"[{etiket}] En kötü 5 fotoğraf: " + ", ".join(f"{adlar[i]} ({hatalar[i]:.2f} px)" for i in sira[:5]))
        # Düşük hata tek başına yetmez: tahta hep kameraya dik durursa f ile mesafe ayrılamaz (3 Kasım sınıfta:
        # eğim en çok 8°, RMS 0,36 px ama f 841-983 arasında oynuyordu, R'de 8561).
        egim = np.array([np.degrees(np.arccos(min(1.0, abs(cv2.Rodrigues(r)[0][2, 2])))) for r in rv])
        print(f"[{etiket}] Tahta eğimi: ortanca {np.median(egim):.0f}°, en çok {egim.max():.0f}°; "
              f"20°'den eğik fotoğraf {int((egim > 20).sum())} tane")
        if (egim > 20).sum() < 8:
            print(f"[{etiket}] UYARI: 20°'den eğik fotoğraf 8'den az. f güvenilmez; tahtayı 30-45° eğerek fotoğraf ekle.")
            gecti = False
        if not 600 < K[0, 0] < 2500 or abs(K[0, 0] - K[1, 1]) > 0.05 * K[0, 0]:
            print(f"[{etiket}] UYARI: f mantıksız (C270 720p için ~800-1500 px, fx ≈ fy beklenir).")
            gecti = False
        if rms >= KABUL_IC_PX:
            gecti = False
            print(f"[{etiket}] Öneri: listenin başındaki fotoğrafları (hem _L hem _R'yi değil, yalnız bu kameranınkini) "
                  "silip yeniden çalıştır.")

        yaml_yaz(os.path.join(klasor, f"ic_{etiket}.yaml"), K=K, D=D, genislik=boyut[0], yukseklik=boyut[1],
                 rms=rms, fotograf=len(noktalar), kose_x=kose[0], kose_y=kose[1], kare_mm=kare_mm,
                 tarih=datetime.now().isoformat(timespec="seconds"))
        print(f"[{etiket}] Kaydedildi: {os.path.join(klasor, f'ic_{etiket}.yaml')}")
    return gecti


# --------------------------------------------------------------------------- stereo kalibrasyon

def stereo_kalibrasyon(klasor, ic_klasor, kose, kare_mm, olculen_baz_cm=None, ic_iyilestir=False):
    ic = {e: yaml_oku(os.path.join(ic_klasor, f"ic_{e}.yaml"), "K", "D", "genislik", "yukseklik") for e in "LR"}
    obj = tahta_noktalari(kose, kare_mm)
    nL, nR, adlar, boyut = [], [], [], None
    yollar = sorted(glob.glob(os.path.join(klasor, "*_L.png")))
    for yL in yollar:
        yR = yL[:-6] + "_R.png"
        if not os.path.exists(yR):
            continue
        kL, b = kose_bul(yL, kose)
        kR, _ = kose_bul(yR, kose)
        boyut = boyut or b
        if kL is not None and kR is not None:
            nL.append(kL)
            nR.append(kR)
            adlar.append(os.path.basename(yL)[:-6])
    print(f"{len(yollar)} çift, tahta {len(nL)} çiftte İKİ kamerada da bulundu.")
    if len(nL) < 8:
        print("En az 8 çift gerekli (önerilen 20). Tahta iki görüntüde de tamamen görünmeli.")
        return False
    if (int(ic["L"]["genislik"]), int(ic["L"]["yukseklik"])) != tuple(boyut):
        print(f"UYARI: iç kalibrasyon {int(ic['L']['genislik'])}x{int(ic['L']['yukseklik'])}, "
              f"stereo fotoğrafları {boyut[0]}x{boyut[1]}. Çözünürlük aynı olmalı.")
        return False

    # Varsayılan: iç parametreler sabit, yalnız iki kameranın birbirine göre yeri (R, T) hesaplanır.
    # --ic-iyilestir: iç kalibrasyon başlangıç alınır, f ve merkez stereo çiftleriyle birlikte iyileştirilir
    # (3 Kasım: yakın eğik fotoğraflar tahta bükülmesinden 1-2 px hatalıydı, f %1-2 belirsiz kaldı).
    bayrak = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_K3) if ic_iyilestir else cv2.CALIB_FIX_INTRINSIC
    rms, K1, D1, K2, D2, R, T, E, F, _, _, cift_hata = cv2.stereoCalibrateExtended(
        [obj] * len(nL), nL, nR, ic["L"]["K"].copy(), ic["L"]["D"].copy(), ic["R"]["K"].copy(), ic["R"]["D"].copy(),
        boyut, np.eye(3), np.zeros((3, 1)), flags=bayrak, criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-7))
    if ic_iyilestir:
        print(f"İç parametreler iyileştirildi: f L {ic['L']['K'][0, 0]:.1f} -> {K1[0, 0]:.1f}, "
              f"R {ic['R']['K'][0, 0]:.1f} -> {K2[0, 0]:.1f} px")
    baz_mm = float(np.linalg.norm(T))
    aci = np.degrees(cv2.Rodrigues(R)[0].ravel())
    gecti = rms <= KABUL_STEREO_PX
    print(f"Stereo hata (RMS): {rms:.3f} px  ->  {'GEÇTİ' if gecti else 'GEÇMEDİ'} (kabul ≤ {KABUL_STEREO_PX} px)")
    if not gecti:
        # Çift başına hata, stereo çözümün kendi artığıdır (tahtanın duruşu iki görüntüye birlikte oturtulmuş).
        # Duruş yalnız L'den bulunup R'ye taşınırsa L'deki küçük derinlik hatası R'de piksellerce görünür ve iyi
        # çiftler kötü sanılır (3 Kasım verisi: 0,4 px'lik çift 6 px görünüyordu).
        # Listenin başındaki çiftler (bükük tahta, bulanık, kıpırdamış) silinip yeniden çalıştırılır.
        hatalar = np.sqrt(np.mean(cift_hata.reshape(-1, 2) ** 2, axis=1))
        sira = np.argsort(hatalar)[::-1]
        print("En kötü 8 çift (sil, yeniden çalıştır): "
              + ", ".join(f"{adlar[i]} ({hatalar[i]:.2f} px)" for i in sira[:8]))
    print(f"Hesaplanan baz: {baz_mm / 10:.2f} cm   (T = {T.ravel()[0]:.1f}, {T.ravel()[1]:.1f}, {T.ravel()[2]:.1f} mm)")
    print(f"R'nin L'ye göre dönmesi (x, y, z): {aci[0]:+.2f}°, {aci[1]:+.2f}°, {aci[2]:+.2f}°")
    if olculen_baz_cm:
        fark = (baz_mm / 10 - olculen_baz_cm) / olculen_baz_cm
        baz_ok = abs(fark) <= KABUL_BAZ_ORAN
        gecti = gecti and baz_ok
        print(f"Ölçülen baz {olculen_baz_cm:.2f} cm -> fark %{100 * fark:+.2f}  ->  "
              f"{'GEÇTİ' if baz_ok else 'GEÇMEDİ'} (kabul ≤ %{100 * KABUL_BAZ_ORAN:.0f})")
    else:
        print("Ölçülen bazı --olculen-baz ile verirsen kabulü de kontrol eder.")
    if T.ravel()[0] > 0:
        print("UYARI: R kamerası L'nin SOLUNDA çıktı. L ve R yer değiştirmiş olabilir: kamera.py'de 'x' ile düzelt, "
              "stereo fotoğraflarını yeniden çek.")
        gecti = False

    yol = os.path.join(klasor, "stereo.yaml")
    yaml_yaz(yol, K1=K1, D1=D1, K2=K2, D2=D2, R=R, T=T, E=E, F=F, genislik=boyut[0], yukseklik=boyut[1],
             rms=rms, baz_mm=baz_mm, cift=len(nL), kare_mm=kare_mm, tarih=datetime.now().isoformat(timespec="seconds"))
    print(f"Kaydedildi: {yol}")
    return gecti


# --------------------------------------------------------------------------- tam kalibrasyon (tahta şekli çözülerek)

def ortak_cozum(obj, nL, nR, boyut):
    """İki kameranın f, merkez, k1, k2'si + tahta şekli + R, T + bütün tahta duruşları tek en küçük kareler hesabında.

    Kameralar ayrı ayrı çözülürse görüntü merkezindeki küçük hata R'ye sızar ve tahtanın gösterildiği uzaklığın
    ötesinde (5 m) santimlerce hata yapar; ortak çözüm iki kamerayı birbirine bağlar. fx = fy ve teğetsel bükülme
    sıfır alınır: serbestken merkezle karışıyorlar."""
    n, m = len(nL), len(obj)
    obj = obj.astype(np.float64)
    bayrak = cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_ASPECT_RATIO
    K0 = np.array([[1450, 0, boyut[0] / 2], [0, 1450, boyut[1] / 2], [0, 0, 1.0]])
    ic = [cv2.calibrateCamera([obj.astype(np.float32)] * n, nok, boyut, K0.copy(), None,
                              flags=bayrak | cv2.CALIB_USE_INTRINSIC_GUESS) for nok in (nL, nR)]

    def goreli(i):
        RL, RR = cv2.Rodrigues(ic[0][3][i])[0], cv2.Rodrigues(ic[1][3][i])[0]
        R_ = RR @ RL.T
        return np.r_[cv2.Rodrigues(R_)[0].ravel(), (ic[1][4][i] - R_ @ ic[0][4][i]).ravel()]

    # g: [f, cx, cy, k1, k2] x 2 + [dönme, öteleme]
    g = np.r_[[q for k in ic for q in (k[1][0, 0], k[1][0, 2], k[1][1, 2], k[2].ravel()[0], k[2].ravel()[1])],
              np.median([goreli(i) for i in range(n)], axis=0)]
    durus = [np.r_[ic[0][3][i].ravel(), ic[0][4][i].ravel()] for i in range(n)]
    X = obj.copy()
    sapma = np.tile([0.2, 0.2, 10.0], (m, 1))     # şekil için ön bilgi: baskı düzlemde 0,2 mm, dalga 10 mm
    adim_g = np.r_[[1e-2, 1e-2, 1e-2, 1e-5, 1e-4] * 2, [1e-6] * 3, [1e-3] * 3]
    adim_p = np.r_[[1e-6] * 3, [1e-3] * 3]

    def kam(q):
        return np.array([[q[0], 0, q[1]], [0, q[0], q[2]], [0, 0, 1.0]]), np.array([q[3], q[4], 0, 0, 0])

    def artik(g, p, X, i):
        a = cv2.projectPoints(X, p[:3], p[3:], *kam(g[:5]))[0] - nL[i]
        r, t = cv2.composeRT(p[:3], p[3:], g[10:13], g[13:16])[:2]
        return np.r_[a.ravel(), (cv2.projectPoints(X, r, t, *kam(g[5:10]))[0] - nR[i]).ravel()]

    def bedel(g, durus, X):
        return sum(np.sum(artik(g, durus[i], X, i) ** 2) for i in range(n)) + np.sum(((X - obj) / sapma) ** 2)

    ng, satir = 16, np.arange(4 * m).reshape(2, m, 2)
    lam, eski = 1e-4, bedel(g, durus, X)
    for _ in range(60):
        A, B = np.zeros((ng + 3 * m,) * 2), np.zeros(ng + 3 * m)
        d = 1 / sapma.ravel() ** 2
        A[range(ng, ng + 3 * m), range(ng, ng + 3 * m)] = d
        B[ng:] = d * (X - obj).ravel()
        parca = []
        for i in range(n):
            r = artik(g, durus[i], X, i)
            J = np.zeros((4 * m, ng + 3 * m))
            for j in range(ng):
                h = np.zeros(ng)
                h[j] = adim_g[j]
                J[:, j] = (artik(g + h, durus[i], X, i) - r) / adim_g[j]
            for j in range(3):                     # her köşe yalnız kendi izdüşümünü etkiler: hepsi birden oynatılır
                h = np.zeros(3)
                h[j] = 1e-3
                f = (artik(g, durus[i], X + h, i) - r) / 1e-3
                for c in range(2):
                    for u in range(2):
                        J[satir[c, :, u], ng + 3 * np.arange(m) + j] = f[satir[c, :, u]]
            Jp = np.array([(artik(g, durus[i] + np.eye(6)[j] * adim_p[j], X, i) - r) / adim_p[j] for j in range(6)]).T
            A += J.T @ J
            B += J.T @ r
            parca.append((Jp.T @ Jp, J.T @ Jp, Jp.T @ r))
        for _ in range(10):                        # Levenberg-Marquardt: bedel düşene kadar sönümü artır
            S, b = A + lam * np.diag(np.diag(A)), B.copy()
            V = []
            for U, W, q in parca:
                Ui = np.linalg.inv(U + lam * np.diag(np.diag(U)))
                V.append(Ui)
                S = S - W @ Ui @ W.T
                b = b - W @ Ui @ q
            dg = -np.linalg.solve(S, b)
            g2, X2 = g + dg[:ng], X + dg[ng:].reshape(m, 3)
            durus2 = [p - Ui @ (q + W.T @ dg) for p, Ui, (U, W, q) in zip(durus, V, parca)]
            yeni = bedel(g2, durus2, X2)
            if yeni < eski:
                break
            lam *= 10
        else:
            break
        bitti = (eski - yeni) < 1e-5 * eski
        g, durus, X, eski, lam = g2, durus2, X2, yeni, max(lam / 10, 1e-9)
        if bitti:
            break

    hatalar = np.array([np.sqrt(np.mean(artik(g, durus[i], X, i) ** 2) * 2) for i in range(n)])
    S = A.copy()
    for U, W, q in parca:
        S = S - W @ np.linalg.inv(U) @ W.T
    kov = np.linalg.pinv(S)[:ng, :ng] * np.mean(hatalar ** 2) / 2
    (K1, D1), (K2, D2) = kam(g[:5]), kam(g[5:10])
    R, T = cv2.Rodrigues(g[10:13])[0], g[13:16].reshape(3, 1)

    def belirsizlik(z_m):
        """Ortadaki, z_m uzaktaki topun mesafesinde kalibrasyon belirsizliği (mm, 1 sigma)."""
        orta = (-R.T @ T).ravel() / 2
        P = (orta + [0, 0, 1000.0 * z_m]).reshape(1, 1, 3)
        uL = cv2.projectPoints(P, np.zeros(3), np.zeros(3), K1, D1)[0]
        uR = cv2.projectPoints(P, g[10:13], g[13:16], K2, D2)[0]

        def mesafe(q):
            (Ka, Da), (Kb, Db) = kam(q[:5]), kam(q[5:10])
            R_, t_ = cv2.Rodrigues(q[10:13])[0], q[13:16].reshape(3, 1)
            a, b = (cv2.undistortPoints(w, k_, d_).reshape(2, 1) for w, k_, d_ in ((uL, Ka, Da), (uR, Kb, Db)))
            Y = cv2.triangulatePoints(np.eye(3, 4), np.hstack([R_, t_]), a, b)
            return np.linalg.norm((Y[:3] / Y[3]).ravel() + (R_.T @ t_).ravel() / 2)
        h = adim_g * 10
        J = np.array([(mesafe(g + np.eye(ng)[j] * h[j]) - mesafe(g - np.eye(ng)[j] * h[j])) / (2 * h[j]) for j in range(ng)])
        return float(np.sqrt(J @ kov @ J))

    return K1, D1, K2, D2, R, T, X, durus, hatalar, belirsizlik


def tam_kalibrasyon(klasor, kose, kare_mm, olculen_baz_cm=None):
    """İç parametreler, tahtanın gerçek (dalgalı) şekli ve R, T aynı çiftlerden.

    Neden: 3 Kasım'da kâğıt bükülmüştü; düz varsayınca f ~1285 px çıktı, 23 Aralık çekimleri 1420-1445 px veriyor.
    Tahta çekim boyunca AYNI biçimde kalmalı: 23 Aralık'ta kâğıt pozdan poza esnedi ve top mesafesi lazerden %2-4
    kısa çıktı. Kâğıt sert levhaya yapışık olmalı; sonuç ölçümden önce mutlaka lazerle karşılaştırılmalı."""
    obj = tahta_noktalari(kose, kare_mm)
    nL, nR, adlar, boyut = [], [], [], None
    yollar = sorted(glob.glob(os.path.join(klasor, "*_L.png")))
    yollar = [y for y in yollar if os.path.exists(y[:-6] + "_R.png")]
    with ThreadPoolExecutor(4) as havuz:
        bulunan = list(havuz.map(lambda y: (kose_bul(y, kose), kose_bul(y[:-6] + "_R.png", kose)), yollar))
    for yL, ((kL, b), (kR, _)) in zip(yollar, bulunan):
        boyut = boyut or b
        if kL is not None and kR is not None:
            nL.append(kL)
            nR.append(kR)
            adlar.append(os.path.basename(yL)[:-6])
    n = len(adlar)
    print(f"{len(yollar)} çift, tahta {n} çiftte İKİ kamerada da bulundu.")
    if n < 15:
        print("En az 15 çift gerekli (önerilen 25-30, çoğu 30-45° eğik).")
        return False

    K1, D1, K2, D2, R, T, sekil, durus, hatalar, belirsizlik = ortak_cozum(obj, nL, nR, boyut)
    rms, baz_mm = float(np.sqrt(np.mean(hatalar ** 2))), float(np.linalg.norm(T))
    for e, K in (("L", K1), ("R", K2)):
        print(f"[{e}] f {K[0, 0]:.0f} px, merkez ({K[0, 2]:.0f}, {K[1, 2]:.0f})")
    print(f"Tahtanın dalgası {np.ptp(sekil[:, 2]):.1f} mm")
    print("Kalibrasyonun kendisinden beklenen mesafe hatası (alt sınır): "
          + ", ".join(f"{z} m'de ±{belirsizlik(z) / 10:.1f} cm" for z in (3, 5)))
    t = T.ravel()
    E = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]]) @ R
    F = np.linalg.inv(K2).T @ E @ np.linalg.inv(K1)

    # 3) Kabul
    gecti = True

    def olcut(tamam, metin):
        nonlocal gecti
        gecti = gecti and tamam
        print(f"  {'GEÇTİ  ' if tamam else 'GEÇMEDİ'} {metin}")

    egim = np.array([np.degrees(np.arccos(min(1.0, abs(cv2.Rodrigues(p[:3])[0][2, 2])))) for p in durus])
    # Kameralar birbirine göre döndüyse ilk ve son çiftlerin epipolar uzaklığı (işaretli) ayrışır
    epi = []
    for kL, kR in zip(nL, nR):
        a = cv2.undistortPoints(kL.astype(np.float64), K1, D1).reshape(-1, 2)
        b = cv2.undistortPoints(kR.astype(np.float64), K2, D2).reshape(-1, 2)
        c = np.c_[a, np.ones(len(a))] @ E.T
        epi.append(np.mean(np.sum(c * np.c_[b, np.ones(len(b))], axis=1) / np.hypot(c[:, 0], c[:, 1])) * K2[0, 0])
    ucte = max(3, n // 3)
    kayma = abs(float(np.median(epi[-ucte:]) - np.median(epi[:ucte])))
    print("Kabul:")
    olcut(rms <= KABUL_STEREO_PX, f"stereo RMS {rms:.2f} px (≤ {KABUL_STEREO_PX:.0f})")
    if olculen_baz_cm:
        fark = baz_mm / 10 / olculen_baz_cm - 1
        olcut(abs(fark) <= KABUL_BAZ_ORAN, f"baz {baz_mm:.1f} mm, ölçülen {10 * olculen_baz_cm:.1f} mm, fark "
                                           f"%{100 * fark:+.2f} (≤ %{100 * KABUL_BAZ_ORAN:.0f})")
    else:
        olcut(False, f"baz {baz_mm:.1f} mm; --olculen-baz (cm) verilmedi, karşılaştırılamadı")
    olcut((egim > 20).sum() >= 8, f"20°'den eğik çift {int((egim > 20).sum())} (≥ 8)")
    olcut(kayma <= 1.0, f"çekimin başı ile sonu arasında kameraların birbirine göre kayması {kayma:.1f} px (≤ 1)")
    olcut(t[0] < 0, "R kamerası L'nin sağında" if t[0] < 0 else "R kamerası L'nin SOLUNDA: L/R karışmış")
    f1, f2 = K1[0, 0], K2[0, 0]
    olcut(abs(f1 / f2 - 1) < 0.03 and 1350 < min(f1, f2) and max(f1, f2) < 1600,
          f"f {f1:.0f} / {f2:.0f} px (beklenen 1350-1600 arası ve birbirine %3 yakın)")
    # Çekimin iki yarısı ayrı ayrı çözülünce aynı topa aynı mesafeyi vermeli. RMS'in göremediği hatayı (esneyen kâğıt,
    # kıpırdayan kamera) gösterir; sınır kabaca seçildi, bu yüzden kabul değil uyarı.
    P = (-R.T @ T).ravel() / 2 + [0, 0, 3000.0]
    uL = cv2.projectPoints(P.reshape(1, 1, 3), np.zeros(3), np.zeros(3), K1, D1)[0]
    uR = cv2.projectPoints(P.reshape(1, 1, 3), cv2.Rodrigues(R)[0], T, K2, D2)[0]
    m3 = []
    for J in (range(n // 2), range(n // 2, n)):
        a1, b1, a2, b2, R_, T_ = ortak_cozum(obj, [nL[i] for i in J], [nR[i] for i in J], boyut)[:6]
        Y = cv2.triangulatePoints(np.eye(3, 4), np.hstack([R_, T_]), cv2.undistortPoints(uL, a1, b1).reshape(2, 1),
                                  cv2.undistortPoints(uR, a2, b2).reshape(2, 1))
        m3.append(np.linalg.norm((Y[:3] / Y[3]).ravel() + (R_.T @ T_).ravel() / 2) / 1000)
    ayri = 100 * abs(m3[1] - m3[0]) / 3
    print(f"  {'UYARI  ' if ayri > 1 else 'bilgi  '} çekimin iki yarısı 3 m'deki topa {m3[0]:.3f} ve {m3[1]:.3f} m diyor, "
          f"fark %{ayri:.1f}" + (" (> %1): tahta esnedi ya da kamera kıpırdadı; lazer kontrolü olmadan güvenme"
                                 if ayri > 1 else ""))
    if not gecti:
        sira = np.argsort(hatalar)[::-1]
        print("En kötü 8 çift: " + ", ".join(f"{adlar[i]} ({hatalar[i]:.2f} px)" for i in sira[:8]))

    # Geçmeyen kalibrasyon stereo.yaml adını almaz: olcum.py yanlışlıkla kullanmasın
    yol, kotu = os.path.join(klasor, "stereo.yaml"), os.path.join(klasor, "GECMEDI_stereo.yaml")
    if gecti and os.path.exists(kotu):
        os.remove(kotu)
    if not gecti:
        if os.path.exists(yol):
            print(f"UYARI: {yol} önceki bir hesaptan duruyor; bu çekimle güncellenmedi.")
        yol = kotu
    yaml_yaz(yol, K1=K1, D1=D1, K2=K2, D2=D2, R=R, T=T, E=E, F=F / F[2, 2], genislik=boyut[0], yukseklik=boyut[1],
             rms=rms, baz_mm=baz_mm, cift=n, kare_mm=kare_mm, tahta_sekli=sekil, yontem="tam", tarih=datetime.now().isoformat(timespec="seconds"))
    print(f"Kaydedildi: {yol}")
    return gecti


def kayma_testi(klasor, nokta):
    """olcum.csv'de aynı adla yapılan ilk ve son kaydın ortalama top yeri. Eski kalibrasyonla açıldığı için kayıtlar
    'başarısız' görünebilir; ham pikseller yine yazılır, burada yalnız onlar kullanılır."""
    with open(os.path.join(klasor, "olcum.csv"), encoding="utf-8") as f:
        satirlar = [r for r in csv.DictReader(f) if r["nokta"].upper() == nokta.upper()]
    kayitlar = {}
    for r in satirlar:
        kayitlar.setdefault((r["oturum"], r["tekrar"]), []).append(r)
    kayitlar = list(kayitlar.values())
    if len(kayitlar) < 2:
        print(f"'{nokta}' için en az iki kayıt gerekli, {len(kayitlar)} bulundu.")
        return False
    ilk, son = kayitlar[0], kayitlar[-1]
    sure = (float(son[0]["t_L_s"]) - float(ilk[0]["t_L_s"])) / 60
    print(f"İlk ve son kayıt arası {sure:.1f} dakika")
    gecti = sure >= 4.5
    if not gecti:
        print("  GEÇMEDİ süre kısa (en az 5 dakika bekle)")
    for e in "LR":
        ort = []
        for k in (ilk, son):
            d = np.array([[float(r[f"u{e}_A"]), float(r[f"v{e}_A"])] for r in k if r[f"u{e}_A"]])
            if len(d) < 15:
                print(f"  GEÇMEDİ {e}: top yeterince karede bulunamadı ({len(d)}/{len(k)})")
                gecti = False
                break
            ort.append(np.median(d, axis=0))
        if len(ort) == 2:
            fark = ort[1] - ort[0]
            tamam = float(np.hypot(*fark)) <= 1.0
            gecti = gecti and tamam
            print(f"  {'GEÇTİ  ' if tamam else 'GEÇMEDİ'} {e}: yatay {fark[0]:+.2f}, dikey {fark[1]:+.2f} px (≤ 1)")
    return gecti


def kontrol(klasor, kose):
    """Fotoğrafların hangisinde tahta bulunuyor; hiçbirinde yoksa başka köşe sayılarını dener (yanlış --kose)."""
    yollar = sorted(glob.glob(os.path.join(klasor, "*.png")) + glob.glob(os.path.join(klasor, "*.jpg")))
    if not yollar:
        print(f"{klasor} içinde fotoğraf yok.")
        return False
    bulunan = 0
    for y in yollar:
        k, _ = kose_bul(y, kose)
        bulunan += k is not None
        print(f"  {os.path.basename(y)}: {'VAR' if k is not None else 'yok'}")
    print(f"{len(yollar)} fotoğrafın {bulunan} tanesinde {kose[0]}x{kose[1]} iç köşeli tahta bulundu.")
    if bulunan:
        return True
    print("Hiçbirinde bulunmadı. Son fotoğrafta başka köşe sayıları deneniyor (biraz sürer)...")
    gri = cv2.imread(yollar[-1], cv2.IMREAD_GRAYSCALE)
    for nx in range(12, 3, -1):
        for ny in range(min(nx, 9), 2, -1):
            for boyut in ((nx, ny), (ny, nx)):
                ok, _ = cv2.findChessboardCornersSB(gri, boyut, flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
                if ok:
                    print(f"BULUNDU: tahta {boyut[0]}x{boyut[1]} iç köşe ({boyut[0] + 1}x{boyut[1] + 1} kare). "
                          f"Komutlarda --kose {boyut[0]} {boyut[1]} kullan.")
                    return False
    print("Hiçbir köşe sayısıyla bulunamadı: tahta tamamen kadrajda mı, yansıma/bulanıklık var mı, ışık yeterli mi?")
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    alt = ap.add_subparsers(dest="is_", required=True)
    pk = alt.add_parser("kontrol", help="kayıtlı fotoğraflarda tahta aranır")
    pk.add_argument("--klasor", required=True)
    pk.add_argument("--kose", nargs=2, type=int, required=True, metavar=("YATAY", "DIKEY"))
    for ad in ("ic", "stereo"):
        p = alt.add_parser(ad)
        p.add_argument("--klasor", required=True)
        p.add_argument("--kose", nargs=2, type=int, required=True, metavar=("YATAY", "DIKEY"))
        p.add_argument("--kare", type=float, required=True, help="kare kenarı, mm")
        if ad == "stereo":
            p.add_argument("--ic", required=True, help="ic_L.yaml ve ic_R.yaml'ın olduğu klasör")
            p.add_argument("--olculen-baz", type=float, help="şerit metre/lazerle ölçülen kamera aralığı, cm")
            p.add_argument("--ic-iyilestir", action="store_true",
                           help="f ve merkezi stereo çiftleriyle birlikte iyileştir (iç kalibrasyon zayıfsa)")
    pt = alt.add_parser("tam", help="iç + stereo aynı çiftlerden, tahta dalgası çözülerek (önerilen)")
    pt.add_argument("--klasor", required=True)
    pt.add_argument("--kose", nargs=2, type=int, required=True, metavar=("YATAY", "DIKEY"))
    pt.add_argument("--kare", type=float, required=True, help="kare kenarı, mm")
    pt.add_argument("--olculen-baz", type=float, help="mercekten merceğe ölçülen aralık, cm")
    py = alt.add_parser("kayma", help="bekleme testi: sabit topun yeri kaydı mı")
    py.add_argument("--klasor", required=True)
    py.add_argument("--nokta", default="B")
    a = ap.parse_args()
    if a.is_ == "kontrol":
        kontrol(a.klasor, a.kose)
        return
    if a.is_ == "tam":
        ok = tam_kalibrasyon(a.klasor, a.kose, a.kare, a.olculen_baz)
    elif a.is_ == "kayma":
        ok = kayma_testi(a.klasor, a.nokta)
    elif a.is_ == "ic":
        ok = ic_kalibrasyon(a.klasor, a.kose, a.kare)
    else:
        ok = stereo_kalibrasyon(a.klasor, a.ic, a.kose, a.kare, a.olculen_baz, a.ic_iyilestir)
    print("\nSONUÇ:", "kabul ölçütleri geçti." if ok else "kabul ölçütlerinden en az biri geçmedi (yukarıya bak).")


if __name__ == "__main__":
    main()
