"""Drone tespiti için veri hazırlığı: Anti-UAV300 (görünür), Svanström (görünür), MAV-VID, AOT -> YOLO.

Yaptıkları:
  * Bütün kareleri GRİ tonlamaya çevirir (tek kanal JPEG; Ultralytics okurken 3 kanala kopyalar) ve uzun kenarı
    en çok 1280 px olacak şekilde küçültür (nihai kamera 1280×800). Etiketler normalize olduğu için değişmez.
  * Ayrımı VİDEO (Anti-UAV'da KAYIT) düzeyinde yapar; aynı video/kayıt iki kümeye düşmez (sonda denetlenir).
  * Kümeler: train, val (eşik seçimi burada), test (drone'lu, metrikler), fa_test (drone'suz, yanlış alarm/dk).
  * Çıktı: <KOK>/yolo/{images,labels}/<küme>/<kaynak>__<video>__<kare>.jpg|.txt, <küme>.txt listeleri,
    ayrim.csv (video -> küme), data.yaml, ozet.txt.

Kullanım (mcos-decoder kurulu ortamla):
  python hazirla.py               # tam çalıştırma
  python hazirla.py --deneme 2    # her kaynaktan her kümede en çok 2 video, çıktı <KOK>/yolo_deneme
"""
import argparse
import collections
import concurrent.futures as cf
import csv
import glob
import json
import os
import random
import re

import cv2
import numpy as np

KOK = os.environ.get("BEYSTAR_VERI", "veri")  # veri setleri klasörü
ANTI = os.path.join(KOK, "anti-uav300", "acik")
SVAN = os.path.join(KOK, "svanstrom", "acik", "DroneDetectionThesis-Drone-detection-dataset-e7a6eaf", "Data")
MAV = os.path.join(KOK, "mav-vid", "acik", "mav_vid_dataset")
AOT = os.path.join(KOK, "aot")

TOHUM = 2026
MAKS_KENAR = 1280
JPEG_KALITE = 95
# Kare örnekleme adımı (her N. kare). Ardışık kareler çok benzer; eğitimde seyrek, testte sık.
ADIM = {
    ("anti", "train"): 10, ("anti", "val"): 10, ("anti", "test"): 2,
    ("svan", "train"): 5, ("svan", "val"): 5, ("svan", "test"): 1,
    ("svan_neg", "train"): 10, ("svan_neg", "val"): 10, ("svan_neg", "fa_test"): 1,
    ("mav", "train"): 5, ("mav", "val"): 5, ("mav", "test"): 2,
    ("aot", "fa_test"): 1,
}
FPS = {"anti": 20.0, "svan": 30.0, "svan_neg": 30.0, "mav": None, "aot": 10.0}  # mav: belirtilmemiş
SVAN_BOZUK = {"V_DRONE_106", "V_DRONE_107", "V_DRONE_108"}  # mcos-decoder okuyamadı (veri_setleri.md)
# Anti-UAV görünür videolarında sabit ekran yazısı var (ortada nişangâh, köşelerde metin). Model "nişangâh = drone"
# kısayolunu öğrenmesin diye bu pikseller her karede çevreden doldurulur (inpainting). Maske 80 videodan çıkarıldı.
OSD_MASKE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "anti_uav_osd_maske.png")
_maske = None


def osd_temizle(img):
    global _maske
    if _maske is None:
        _maske = cv2.imread(OSD_MASKE, cv2.IMREAD_GRAYSCALE)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    assert g.shape == _maske.shape, f"beklenmeyen boyut {g.shape}"
    return cv2.inpaint(g, _maske, 3, cv2.INPAINT_TELEA)


# ---------------------------------------------------------------- yardımcılar
def gri_kucult(img):
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    o = MAKS_KENAR / max(h, w)
    if o < 1:
        g = cv2.resize(g, (round(w * o), round(h * o)), interpolation=cv2.INTER_AREA)
    return g


def yolo_satir(x, y, w, h, W, H):
    """Piksel (sol-üst x, y, w, h) -> 'sınıf xc yc w h' (normalize, görüntüye kırpılmış). Geçersizse None."""
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x1 - x0 < 1 or y1 - y0 < 1:
        return None
    return f"0 {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}"


def yaz(cikti, kume, kaynak, video, kare, gri, satirlar):
    ad = f"{kaynak}__{video}__{kare:06d}"
    ip = os.path.join(cikti, "images", kume, ad + ".jpg")
    cv2.imwrite(ip, gri, [cv2.IMWRITE_JPEG_QUALITY, JPEG_KALITE])
    with open(os.path.join(cikti, "labels", kume, ad + ".txt"), "w") as f:
        f.write("\n".join(satirlar) + ("\n" if satirlar else ""))
    return ip, len(satirlar)


def bol(ogeler, oranlar, rng):
    """Listeyi karıştırıp oranlara göre böler (en az 1 öğe/küme, öğe yetiyorsa)."""
    o = list(ogeler)
    rng.shuffle(o)
    n = len(o)
    sinir, top = [], 0
    for r in oranlar[:-1]:
        top += r
        sinir.append(round(n * top))
    parcalar, bas = [], 0
    for s in sinir + [n]:
        parcalar.append(o[bas:s])
        bas = s
    return parcalar


# ---------------------------------------------------------------- işler (her biri bir video)
def is_video(is_):
    """Video dosyasından kare okuyan kaynaklar (anti, svan, svan_neg)."""
    kaynak, video, kume, yol, etiketler, cikti = is_
    adim = ADIM[(kaynak, kume)]
    v = cv2.VideoCapture(yol)
    yollar, kutu, k = [], 0, 0
    while True:
        ok, img = v.read()
        if not ok:
            break
        if k % adim == 0 and (etiketler is None or k < len(etiketler)):
            H, W = img.shape[:2]
            e = None if etiketler is None else etiketler[k]
            if e == "atla":
                k += 1
                continue
            satirlar = []
            if e:
                s = yolo_satir(*e, W, H)
                if s:
                    satirlar.append(s)
            gri = gri_kucult(osd_temizle(img) if kaynak == "anti" else img)
            ip, n = yaz(cikti, kume, kaynak, video, k, gri, satirlar)
            yollar.append(ip)
            kutu += n
        k += 1
    return kaynak, video, kume, yollar, kutu, k


def is_resim(is_):
    """Hazır karelerden okuyan kaynaklar (mav, aot). kareler: [(kare_no, resim_yolu, etiket_satirlari|None)]."""
    kaynak, video, kume, kareler, cikti = is_
    adim = ADIM[(kaynak, kume)]
    yollar, kutu = [], 0
    for sira, (no, rp, satirlar) in enumerate(kareler):
        if sira % adim:
            continue
        img = cv2.imread(rp, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise RuntimeError(f"okunamadı: {rp}")
        ip, n = yaz(cikti, kume, kaynak, video, no, gri_kucult(img), satirlar or [])
        yollar.append(ip)
        kutu += n
    return kaynak, video, kume, yollar, kutu, len(kareler)


# ---------------------------------------------------------------- kaynaklara göre iş listeleri
def isler_anti(rng, cikti, sinir):
    diziler = collections.defaultdict(list)  # kayıt -> [(resmi_küme, dizi_yolu)]
    for d in sorted(glob.glob(os.path.join(ANTI, "*", "*", "visible.json"))):
        dizi = os.path.dirname(d)
        resmi = os.path.basename(os.path.dirname(dizi))
        diziler[os.path.basename(dizi).rsplit("_", 2)[0]].append((resmi, dizi))
    test = sorted(k for k, v in diziler.items() if all(r == "test" for r, _ in v))
    digerleri = sorted(k for k in diziler if k not in test)
    assert not any(r == "test" for k in digerleri for r, _ in diziler[k]), "test kaydı başka kümeyle karışık"
    train, val = bol(digerleri, [22 / 27, 5 / 27], rng)
    isler = []
    for kume, kayitlar in (("train", train), ("val", val), ("test", test)):
        for kayit in kayitlar:
            for _, dizi in diziler[kayit][:sinir]:
                j = json.load(open(os.path.join(dizi, "visible.json")))
                et = []
                for var, r in zip(j["exist"], j["gt_rect"]):
                    if not var:
                        et.append(None)            # hedef yok -> boş etiket (arka plan)
                    elif isinstance(r, list) and len(r) == 4 and r[2] > 0 and r[3] > 0:
                        et.append(tuple(r))
                    else:
                        et.append("atla")          # var deniyor ama kutu yok -> belirsiz, kullanma
                video = f"{kayit}__{os.path.basename(dizi)}"
                isler.append(("anti", video, kume, os.path.join(dizi, "visible.mp4"), et, cikti))
    return isler, {"train": train, "val": val, "test": test}


def isler_svan(rng, cikti, sinir):
    import mcos_decoder
    import openpyxl
    wb = openpyxl.load_workbook(os.path.join(SVAN, "Video_dataset_description.xlsx"), read_only=True, data_only=True)
    bin_ = {}
    for r in list(wb.worksheets[0].iter_rows(values_only=True))[1:]:
        if r[0] == "V":
            bin_[f"V_{r[1]}_{int(r[2]):03d}"] = r[3]
    videolar = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(SVAN, "Video_V", "V_*.mp4")))
    isler, ayrim = [], {}
    # Drone videoları: uzaklık kutusuna göre katmanlı 70/15/15
    drone = [v for v in videolar if "_DRONE_" in v and v not in SVAN_BOZUK]
    for b in sorted({bin_[v] for v in drone}):
        tr, va, te = bol([v for v in drone if bin_[v] == b], [0.70, 0.15, 0.15], rng)
        for kume, vs in (("train", tr), ("val", va), ("test", te)):
            ayrim.setdefault(kume, []).extend(vs)
    for kume in ("train", "val", "test"):
        for v in sorted(ayrim[kume])[:sinir]:
            b = mcos_decoder.load_groundtruth(os.path.join(SVAN, "Video_V", v + "_LABELS.mat"))[1:]  # +1 kayma
            isler.append(("svan", v, kume, os.path.join(SVAN, "Video_V", v + ".mp4"), b, cikti))
    # Drone'suz videolar: sınıfa göre katmanlı 40 eğitim / 15 doğrulama / 45 yanlış alarm testi
    for sinif in ("AIRPLANE", "BIRD", "HELICOPTER"):
        tr, va, fa = bol([v for v in videolar if f"_{sinif}_" in v], [0.40, 0.15, 0.45], rng)
        for kume, vs in (("train", tr), ("val", va), ("fa_test", fa)):
            ayrim.setdefault("neg_" + kume, []).extend(vs)
            for v in sorted(vs)[:sinir]:
                isler.append(("svan_neg", v, kume, os.path.join(SVAN, "Video_V", v + ".mp4"), None, cikti))
    return isler, ayrim


def isler_mav(rng, cikti, sinir):
    def kareler(resmi):
        d = collections.defaultdict(list)
        for p in glob.glob(os.path.join(MAV, resmi, "img", "*.jpg")):
            vid, no = os.path.basename(p)[:-4].split("_")
            satirlar = []
            t = p[:-4] + ".txt"
            if os.path.exists(t):
                for s in open(t).read().split("\n"):
                    s = s.split()
                    if len(s) == 5:  # sınıf 'dron' (0) -> 0
                        satirlar.append("0 " + " ".join(f"{float(x):.6f}" for x in s[1:]))
            d[vid].append((int(no), p, satirlar))
        return {k: sorted(v) for k, v in d.items()}
    resmi_tr, resmi_va = kareler("train"), kareler("val")
    tr, va = bol(sorted(resmi_tr), [45 / 53, 8 / 53], rng)
    isler = []
    # Numaralar her resmî klasörde 1'den başlıyor (train/1 ile val/1 farklı videolar, görsel olarak denetlendi):
    # video adı resmî klasör önekiyle tekilleştirilir.
    for kume, vids, kaynak_d, onek in (("train", tr, resmi_tr, "tr"), ("val", va, resmi_tr, "tr"),
                                        ("test", sorted(resmi_va), resmi_va, "va")):
        for v in sorted(vids)[:sinir]:
            isler.append(("mav", f"{onek}{v}", kume, kaynak_d[v], cikti))
    return isler, {"train": tr, "val": va, "test": sorted(resmi_va)}


def isler_aot(cikti, sinir):
    isler = []
    for r in list(csv.DictReader(open(os.path.join(AOT, "secilen_ucuslar.csv"), encoding="utf-8")))[:sinir]:
        u = r["flight_id"]
        pngler = sorted(glob.glob(os.path.join(AOT, "Images", u, "*.png")))
        isler.append(("aot", u[:12], "fa_test", [(i, p, None) for i, p in enumerate(pngler)], cikti))
    return isler


# ---------------------------------------------------------------- ana akış
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deneme", type=int, default=0, help="her kaynak/küme için en çok N video")
    ap.add_argument("--kaynaklar", nargs="+", default=["anti", "svan", "mav", "aot"])
    ap.add_argument("--is-parcacigi", type=int, default=8)
    a = ap.parse_args()
    sinir = a.deneme or None
    cikti = os.path.join(KOK, "yolo_deneme" if a.deneme else "yolo")
    for t in ("images", "labels"):
        for k in ("train", "val", "test", "fa_test"):
            os.makedirs(os.path.join(cikti, t, k), exist_ok=True)

    isler_v, isler_r, ayrimlar = [], [], {}
    if "anti" in a.kaynaklar:
        i, ayrimlar["anti"] = isler_anti(random.Random(TOHUM), cikti, sinir)
        isler_v += i
    if "svan" in a.kaynaklar:
        i, ayrimlar["svan"] = isler_svan(random.Random(TOHUM + 1), cikti, sinir)
        isler_v += i
    if "mav" in a.kaynaklar:
        i, ayrimlar["mav"] = isler_mav(random.Random(TOHUM + 2), cikti, sinir)
        isler_r += i
    if "aot" in a.kaynaklar:
        isler_r += isler_aot(cikti, sinir)

    yeni = []
    with cf.ProcessPoolExecutor(a.is_parcacigi) as ex:
        isler = [ex.submit(is_video, x) for x in isler_v] + [ex.submit(is_resim, x) for x in isler_r]
        for n, f in enumerate(cf.as_completed(isler), 1):
            yeni.append(f.result())
            if n % 25 == 0 or n == len(isler):
                print(f"{n}/{len(isler)} video", flush=True)

    # Her kaynak grubunun sonucu ayrı saklanır; listeler o ana kadar işlenmiş bütün kaynaklardan kurulur
    # (ör. AOT indirmesi bitince yalnız --kaynaklar aot ile çalıştırmak öncekileri silmez).
    for grup in a.kaynaklar:
        kayit = [r for r in yeni if r[0].split("_")[0] == grup]
        json.dump({"sonuc": kayit, "ayrim": ayrimlar.get(grup)},
                  open(os.path.join(cikti, f"meta_{grup}.json"), "w", encoding="utf-8"), ensure_ascii=False)
    sonuc, ayrimlar = [], {}
    for m in sorted(glob.glob(os.path.join(cikti, "meta_*.json"))):
        d = json.load(open(m, encoding="utf-8"))
        sonuc += [tuple(r) for r in d["sonuc"]]
        if d["ayrim"]:
            ayrimlar[os.path.basename(m)[5:-5]] = d["ayrim"]

    # Listeler ve ayrım dosyası
    listeler = collections.defaultdict(list)
    with open(os.path.join(cikti, "ayrim.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["kaynak", "video", "kume", "secilen_kare", "toplam_kare", "kutu", "fps"])
        for kaynak, video, kume, yollar, kutu, toplam in sorted(sonuc):
            listeler[kume] += yollar
            w.writerow([kaynak, video, kume, len(yollar), toplam, kutu, FPS[kaynak] or ""])
    for kume, y in listeler.items():
        with open(os.path.join(cikti, kume + ".txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(sorted(y)) + "\n")
    with open(os.path.join(cikti, "data.yaml"), "w", encoding="utf-8") as f:
        f.write(f"path: {cikti}\ntrain: train.txt\nval: val.txt\ntest: test.txt\nnames:\n  0: drone\n")

    # Denetim: hiçbir video (Anti-UAV'da kayıt) iki kümede yok
    kume_of = collections.defaultdict(set)
    for kaynak, video, kume, *_ in sonuc:
        anahtar = video.split("__")[0] if kaynak == "anti" else video
        kume_of[(kaynak.replace("_neg", ""), anahtar)].add(kume)
    cakisma = {k: v for k, v in kume_of.items() if len(v) > 1}
    ozet = [f"çakışma (iki kümede olan video/kayıt): {len(cakisma)} {list(cakisma.items())[:5]}"]
    tablo = collections.defaultdict(lambda: [0, 0, 0])
    for kaynak, video, kume, yollar, kutu, _ in sonuc:
        t = tablo[(kaynak, kume)]
        t[0] += 1
        t[1] += len(yollar)
        t[2] += kutu
    ozet.append("kaynak  küme  video  kare  kutu")
    for (kaynak, kume), (nv, nk, nb) in sorted(tablo.items()):
        ozet.append(f"{kaynak:9s} {kume:8s} {nv:5d} {nk:7d} {nb:7d}")
    ozet.append("ayrım (tohum %d): %s" % (TOHUM, json.dumps(ayrimlar, ensure_ascii=False)))
    open(os.path.join(cikti, "ozet.txt"), "w", encoding="utf-8").write("\n".join(ozet) + "\n")
    print("\n".join(ozet[:-1]))
    if cakisma:
        raise SystemExit("HATA: aynı video iki kümede")


if __name__ == "__main__":
    main()
