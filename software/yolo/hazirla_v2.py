"""v2 veri seti: çok sınıflı (drone / uçak / kuş / helikopter) ve daha çok negatif.

v1'in teşhisi (20 Ara): yanlış alarmların çoğu uçak (Svanström uçak karelerinin %27,7'si "drone"). Nedenler:
eğitimde drone'suz kare az (%7, her 10. kare) ve Svanström'ün uçak/kuş/helikopter kutuları kullanılmamıştı
(yalnız boş arka plan). v2:
  * Svanström uçak/kuş/helikopter videoları kendi sınıflarıyla etiketlenir (1 uçak, 2 kuş, 3 helikopter);
    alarm yalnız 0 = drone sınıfında.
  * Bu videolardan eğitimde her 2. kare (v1: 10.), doğrulamada her kare (eşik yanlış alarm sınırına göre seçilecek).
  * Video ayrımı v1 ile AYNI (ayrim.csv); test ve fa_test kareleri aynı → v1 ve v2 aynı sette karşılaştırılır.
  * Diğer bütün kareler v1'den sabit bağlantıyla (hardlink) alınır: ek disk yok.
Etiket kayması: drone videolarında etiket listesi kare sayısı + 1 (ilk etiket atılıyordu). Uçak/kuş/helikopterde
sayılar çoğunlukla eşit; kutu içi/çevre karşıtlığı 6 videoda kaymayı ayırt edemedi (nesneler yavaş). Kural:
liste kare + 1 ise ilk etiket atılır, değilse olduğu gibi.

  <.venv_hazirla python> hazirla_v2.py
"""
import collections
import concurrent.futures as cf
import csv
import os

import cv2

import hazirla as h

V1 = os.path.join(h.KOK, "yolo")
V2 = os.path.join(h.KOK, "yolo_v2")
SINIF = {"AIRPLANE": 1, "BIRD": 2, "HELICOPTER": 3}
ADIM_V2 = {"train": 2, "val": 1}
VIDEO = os.path.join(h.SVAN, "Video_V")


def satir(c, box, W, H):
    s = h.yolo_satir(*box, W, H)
    return None if s is None else str(c) + s[1:]


def is_neg(arg):
    import mcos_decoder
    v, kume = arg
    c = SINIF[v.split("_")[1]]
    g = mcos_decoder.load_groundtruth(os.path.join(VIDEO, v + "_LABELS.mat"))
    cap = cv2.VideoCapture(os.path.join(VIDEO, v + ".mp4"))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if len(g) == n + 1:
        g = g[1:]
    yollar, kutu, k = [], 0, 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if k % ADIM_V2[kume] == 0 and k < len(g):
            H, W = img.shape[:2]
            s = satir(c, g[k], W, H) if g[k] else None
            ip, m = h.yaz(V2, kume, "svan_neg", v, k, h.gri_kucult(img), [s] if s else [])
            yollar.append(ip)
            kutu += m
        k += 1
    return v, kume, yollar, kutu


def main():
    for t in ("images", "labels"):
        for k in ("train", "val", "test", "fa_test"):
            os.makedirs(os.path.join(V2, t, k), exist_ok=True)
    listeler = collections.defaultdict(list)
    # 1) v1'den bağla (svan_neg train/val hariç)
    n = 0
    for kume in ("train", "val", "test", "fa_test"):
        for y in open(os.path.join(V1, kume + ".txt"), encoding="utf-8").read().split("\n"):
            if not y:
                continue
            ad = os.path.basename(y)
            if ad.startswith("svan_neg__") and kume in ("train", "val"):
                continue
            for t, uz in (("images", ".jpg"), ("labels", ".txt")):
                kay = os.path.join(V1, t, kume, ad[:-4] + uz)
                hed = os.path.join(V2, t, kume, ad[:-4] + uz)
                if not os.path.exists(hed):
                    os.link(kay, hed)
            listeler[kume].append(os.path.join(V2, "images", kume, ad))
            n += 1
    print(f"v1'den bağlanan kare: {n}", flush=True)
    # 2) svan_neg train/val yeniden (çok sınıflı, sık)
    isler = [(r["video"], r["kume"]) for r in csv.DictReader(open(os.path.join(V1, "ayrim.csv"), encoding="utf-8"))
             if r["kaynak"] == "svan_neg" and r["kume"] in ("train", "val")]
    sayac = collections.Counter()
    with cf.ProcessPoolExecutor(8) as ex:
        for i, (v, kume, yollar, kutu) in enumerate(ex.map(is_neg, isler), 1):
            listeler[kume] += yollar
            sayac[(kume, v.split("_")[1], "kare")] += len(yollar)
            sayac[(kume, v.split("_")[1], "kutu")] += kutu
            if i % 20 == 0 or i == len(isler):
                print(f"{i}/{len(isler)} video", flush=True)
    for kume, y in listeler.items():
        open(os.path.join(V2, kume + ".txt"), "w", encoding="utf-8").write("\n".join(sorted(y)) + "\n")
    open(os.path.join(V2, "data.yaml"), "w", encoding="utf-8").write(
        f"path: {V2}\ntrain: train.txt\nval: val.txt\ntest: test.txt\n"
        "names:\n  0: drone\n  1: airplane\n  2: bird\n  3: helicopter\n")
    ozet = [f"{k}: {len(v)} kare" for k, v in sorted(listeler.items())]
    ozet += [f"{a} {b} {c}: {d}" for (a, b, c), d in sorted(sayac.items())]
    open(os.path.join(V2, "ozet.txt"), "w", encoding="utf-8").write("\n".join(ozet) + "\n")
    print("\n".join(ozet))


if __name__ == "__main__":
    main()
