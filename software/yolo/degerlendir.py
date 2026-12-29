"""Eğitilmiş YOLO modelinin değerlendirmesi: PG-07 (tespit oranı ≥ %95, yanlış alarm ≤ 1/dk) için sayılar.

İki aşama:
  python degerlendir.py tahmin --agirlik <best.pt> [--veri yolo_v2] [--klasor <önbellek>]   # uzun
  python degerlendir.py analiz [--klasor <önbellek>] [--veri yolo_v2]                       # hızlı
  (--sinir N: her kaynaktan yalnız ilk N video; betiği sınamak için)

Yöntem (ara rapor 4.5.4'teki söz):
  * Güven eşiği yalnız DOĞRULAMA setinde seçilir; test seti eşik seçiminde kullanılmaz. İki eşik raporlanır:
      - F1: doğrulamada F1'i en büyük yapan eşik;
      - YA (yanlış alarm sınırlı): doğrulamadaki drone'suz videolarda "N karenin M'si" kuralıyla ≤ 1 alarm/dk
        sağlayan en düşük eşik (PG-07'nin asıl istediği bu).
  * Çok sınıflı modelde (v2: 0 drone, 1 uçak, 2 kuş, 3 helikopter) alarm ve tespit yalnız 0 = drone sınıfından;
    gerçek kutu olarak da yalnız drone kutuları alınır.
  * Test: duyarlılık (IoU ≥ 0,5), kesinlik, AP50; kaynağa (anti / svan / mav) ve kutu boyuna (kaydedilen görüntüde
    uzun kenar, px) göre. Kaydedilen görüntü uzun kenarı ≤ 1280 px = nihai kamera (1280×800); bizim 8 m'deki
    drone ≈ 83–100 px → "≥ 64 px" satırı senaryoya en yakın olanı.
  * Yanlış alarm (fa_test, drone'suz videolar): kare başına yanlış pozitif oranı p; videonun kendi fps'iyle
    yanlış pozitif kare/dk; 60 Hz'e çevrilmiş p·3600 /dk; kural sonrası alarm açılışı/dk. Kare adımı dosya
    adlarındaki kare numaralarından bulunur (örnekleme ne olursa olsun süre doğru).
"""
import argparse
import collections
import json
import os
import sys

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

KOK = os.environ.get("BEYSTAR_VERI", "veri")  # veri setleri klasörü
VERI = os.path.join(KOK, "yolo")
ONBELLEK = os.path.join(KOK, "degerlendirme")
FPS = {"anti": 20.0, "svan": 30.0, "svan_neg": 30.0, "mav": None, "aot": 10.0}
BOY_SINIR = [16, 32, 64, 96]
MIN_CONF = 0.01  # önbelleğe bu güvenin üstündeki kutular yazılır (AP50 için yeterince düşük)
NEG = ("svan_neg", "aot")


# ---------------------------------------------------------------- yardımcılar
def ad_coz(yol):
    """images/<küme>/<kaynak>__<video>__<kare>.jpg -> (kaynak, video, kare)"""
    p = os.path.basename(yol)[:-4].split("__")
    return p[0], "__".join(p[1:-1]), int(p[-1])


def etiket_oku(yol_img, W, H):
    """YOLO etiketi -> yalnız drone (sınıf 0) kutuları, piksel [x0, y0, x1, y1]."""
    t = yol_img.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep)[:-4] + ".txt"
    kutular = []
    if os.path.exists(t):
        for s in open(t).read().split("\n"):
            s = s.split()
            if len(s) == 5 and s[0] == "0":
                xc, yc, w, h = (float(v) for v in s[1:])
                kutular.append([(xc - w / 2) * W, (yc - h / 2) * H, (xc + w / 2) * W, (yc + h / 2) * H])
    return np.array(kutular, np.float32).reshape(-1, 4)


def iou(a, b):
    """a (n,4), b (m,4) -> (n,m)"""
    x0 = np.maximum(a[:, None, 0], b[None, :, 0])
    y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2])
    y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    k = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    alan = lambda c: (c[:, 2] - c[:, 0]) * (c[:, 3] - c[:, 1])
    return k / (alan(a)[:, None] + alan(b)[None, :] - k + 1e-9)


def eslestir(gt, pred, conf, esik_iou=0.5):
    """Güvene göre sıralı açgözlü eşleştirme. Dönüş: tahmin güvenleri (sıralı), tp mi, her gerçek kutuyu eşleyen
    tahminin güveni (yoksa 0)."""
    sira = np.argsort(-conf)
    pred, conf = pred[sira], conf[sira]
    tp = np.zeros(len(pred), bool)
    gt_conf = np.zeros(len(gt), np.float32)
    if len(gt) and len(pred):
        m = iou(pred, gt)
        kullanildi = np.zeros(len(gt), bool)
        for i in range(len(pred)):
            j = np.argmax(np.where(kullanildi, -1, m[i]))
            if m[i, j] >= esik_iou and not kullanildi[j]:
                tp[i], kullanildi[j], gt_conf[j] = True, True, conf[i]
    return conf, tp, gt_conf


# ---------------------------------------------------------------- 1) tahmin
def tahmin(a):
    from ultralytics import YOLO
    model = YOLO(a.agirlik)
    os.makedirs(ONBELLEK, exist_ok=True)
    for kume in ("val", "test", "fa_test", "dut_test"):
        if not os.path.exists(os.path.join(VERI, kume + ".txt")):
            continue                                       # dut_test yalnız yolo_v3'te var
        yollar = [s for s in open(os.path.join(VERI, kume + ".txt"), encoding="utf-8").read().split("\n") if s]
        if a.sinir:
            videolar = collections.OrderedDict()
            for y in yollar:
                videolar.setdefault(ad_coz(y)[:2], []).append(y)
            secilen = []
            for k in sorted({v[0] for v in videolar}):   # her kaynaktan ilk N video
                secilen += sum([videolar[v] for v in [v for v in videolar if v[0] == k][:a.sinir]], [])
            yollar = secilen
        kayit = []
        for i in range(0, len(yollar), 256):
            parca = yollar[i:i + 256]
            for y, r in zip(parca, model.predict(parca, imgsz=a.imgsz, conf=MIN_CONF, batch=32, half=True,
                                                  verbose=False, max_det=20)):
                H, W = r.orig_shape
                b = r.boxes
                kayit.append({"yol": y, "W": W, "H": H, "kutu": b.xyxy.cpu().numpy().round(1).tolist(),
                              "conf": b.conf.cpu().numpy().round(4).tolist(),
                              "cls": b.cls.cpu().numpy().astype(int).tolist()})
            print(f"{kume}: {min(i + 256, len(yollar))}/{len(yollar)}", flush=True)
        json.dump({"agirlik": os.path.abspath(a.agirlik), "imgsz": a.imgsz, "veri": VERI, "kayit": kayit},
                  open(os.path.join(ONBELLEK, f"tahmin_{kume}.json"), "w"))


# ---------------------------------------------------------------- 2) analiz
def yukle(kume):
    d = json.load(open(os.path.join(ONBELLEK, f"tahmin_{kume}.json")))
    satirlar = []
    for r in d["kayit"]:
        kaynak, video, kare = ad_coz(r["yol"])
        cls = np.array(r.get("cls", [0] * len(r["conf"])), int)
        dr = cls == 0                                  # yalnız drone tahminleri
        gt = etiket_oku(r["yol"], r["W"], r["H"])
        conf, tp, gt_conf = eslestir(gt, np.array(r["kutu"], np.float32).reshape(-1, 4)[dr],
                                     np.array(r["conf"], np.float32)[dr])
        boy = np.maximum(gt[:, 2] - gt[:, 0], gt[:, 3] - gt[:, 1]) if len(gt) else np.zeros(0)
        satirlar.append({"kaynak": kaynak, "video": video, "kare": kare, "conf": conf, "tp": tp,
                         "gt_conf": gt_conf, "boy": boy})
    return d, satirlar


def pr(satirlar, esik):
    tp = sum(int((s["tp"] & (s["conf"] >= esik)).sum()) for s in satirlar)
    fp = sum(int((~s["tp"] & (s["conf"] >= esik)).sum()) for s in satirlar)
    n_gt = sum(len(s["gt_conf"]) for s in satirlar)
    bulunan = sum(int((s["gt_conf"] >= esik).sum()) for s in satirlar)
    return bulunan / max(n_gt, 1), tp / max(tp + fp, 1), n_gt


def ap50(satirlar):
    conf = np.concatenate([s["conf"] for s in satirlar] or [np.zeros(0)])
    tp = np.concatenate([s["tp"] for s in satirlar] or [np.zeros(0, bool)])
    n_gt = sum(len(s["gt_conf"]) for s in satirlar)
    if not n_gt:
        return float("nan")
    sira = np.argsort(-conf)
    ctp, cfp = np.cumsum(tp[sira]), np.cumsum(~tp[sira])
    rec, pre = ctp / n_gt, ctp / np.maximum(ctp + cfp, 1)
    rec, pre = np.r_[0, rec, 1], np.r_[1, pre, 0]
    pre = np.maximum.accumulate(pre[::-1])[::-1]
    return float(np.sum((rec[1:] - rec[:-1]) * pre[1:]))


def videolar(satirlar):
    g = collections.defaultdict(list)
    for s in satirlar:
        g[(s["kaynak"], s["video"])].append(s)
    return {k: sorted(v, key=lambda s: s["kare"]) for k, v in g.items()}


def kural(dizi, n, m):
    """Ardışık kare dizisi (bool) -> alarm açık mı (son n karede ≥ m)."""
    d = np.asarray(dizi, int)
    c = np.convolve(d, np.ones(n, int))[:len(d)]
    return c >= m


def yanlis_alarm(satirlar, esik, n, m):
    """Drone'suz kareler -> (video, kare, dakika, yp kare, kural açılışı)."""
    kare = yp = acilis = 0
    dakika = 0.0
    vs = videolar(satirlar)
    for (kaynak, _), v in vs.items():
        var = [bool((x["conf"] >= esik).any()) for x in v]
        no = [x["kare"] for x in v]
        adim = float(np.median(np.diff(no))) if len(no) > 1 else 1.0
        kare += len(v)
        yp += sum(var)
        dakika += len(v) * adim / FPS[kaynak] / 60
        alarm = kural(var, n, m)
        acilis += int(alarm[0]) + int((alarm[1:] & ~alarm[:-1]).sum()) if len(alarm) else 0
    return len(vs), kare, dakika, yp, acilis


def boy_tablosu(yaz, test, esik):
    boy = np.concatenate([x["boy"] for x in test])
    gc = np.concatenate([x["gt_conf"] for x in test])
    sinirlar = [0] + BOY_SINIR + [1e9]
    for lo, hi in list(zip(sinirlar[:-1], sinirlar[1:])) + [(64, 1e9)]:
        sec = (boy >= lo) & (boy < hi)
        etiket = f"< {hi}" if lo == 0 else (f"≥ {lo}" if hi == 1e9 else f"{lo}–{hi}")
        yaz(f"  {etiket:8s} kutu {int(sec.sum()):6d}  duyarlılık "
            + (f"{100 * (gc[sec] >= esik).mean():5.1f} %" if sec.any() else "  —"))


def rapor_dut(yaz, esik, dut):
    """DUT Anti-UAV test: tek tek resimler (video değil) → kural yok, yanlış alarm/dk yok."""
    r, p, ng = pr(dut, esik)
    yaz(f"[DUT test] {len(dut)} resim, {ng} kutu: duyarlılık {100 * r:.1f} %, kesinlik {100 * p:.1f} %, "
        f"AP50 {ap50(dut):.3f}")
    boy_tablosu(yaz, dut, esik)


def rapor(yaz, ad, esik, test, fa, n, m):
    yaz(f"\n=== Eşik {esik:.2f} ({ad}) ===")
    yaz(f"[Test] IoU ≥ 0,5")
    yaz(f"{'kaynak':8s} {'kare':>7s} {'kutu':>7s} {'duyarlılık':>11s} {'kesinlik':>9s} {'AP50':>6s} "
        f"{'kural sonrası':>14s}")
    for k in ["hepsi", "anti", "svan", "mav"]:
        s = test if k == "hepsi" else [x for x in test if x["kaynak"] == k]
        if not s:
            continue
        r, p, ng = pr(s, esik)
        acik = toplam = 0
        for v in videolar(s).values():
            alarm = kural([bool((x["gt_conf"] >= esik).any()) for x in v], n, m)
            gtli = np.array([len(x["gt_conf"]) > 0 for x in v])
            acik += int((alarm & gtli).sum())
            toplam += int(gtli.sum())
        yaz(f"{k:8s} {len(s):7d} {ng:7d} {100 * r:10.1f} % {100 * p:8.1f} % {ap50(s):6.3f} "
            f"{100 * acik / max(toplam, 1):12.1f} %")
    yaz(f"(kural: son {n} karenin {m}'inde tespit)")
    yaz("[Test] kutu boyuna göre duyarlılık (uzun kenar, px)")
    boy_tablosu(yaz, test, esik)
    yaz("[Yanlış alarm] drone'suz videolar")
    yaz(f"{'kaynak':9s} {'video':>5s} {'kare':>7s} {'süre dk':>8s} {'p (kare)':>10s} {'YP kare/dk':>11s} "
        f"{'60 Hz /dk':>10s} {'kural alarm/dk':>15s}")
    for k in ["svan_neg", "aot", "hepsi"]:
        s = fa if k == "hepsi" else [x for x in fa if x["kaynak"] == k]
        if not s:
            continue
        nv, kare, dakika, yp, acilis = yanlis_alarm(s, esik, n, m)
        p = yp / max(kare, 1)
        yaz(f"{k:9s} {nv:5d} {kare:7d} {dakika:8.1f} {p:10.2e} {yp / dakika:11.2f} "
            f"{p * 3600:10.2f} {acilis / dakika:15.2f}")


def analiz(a):
    cikti = []
    yaz = lambda s="": (cikti.append(s), print(s))
    d, val = yukle("val")
    yaz(f"Ağırlık: {d['agirlik']}  imgsz {d['imgsz']}  veri {d.get('veri', VERI)}")
    esikler = np.round(np.arange(0.05, 0.951, 0.01), 2)
    val_dr = [x for x in val if x["kaynak"] not in NEG]
    val_neg = [x for x in val if x["kaynak"] in NEG]
    f1 = []
    for e in esikler:
        r, p, _ = pr(val, e)
        f1.append(2 * p * r / max(p + r, 1e-9))
    e_f1 = float(esikler[int(np.argmax(f1))])
    r, p, ng = pr(val, e_f1)
    yaz(f"\n[Doğrulama] F1 eşiği {e_f1:.2f}: duyarlılık {100 * r:.1f} %, kesinlik {100 * p:.1f} %, "
        f"F1 {max(f1):.3f}, gerçek kutu {ng}")
    e_ya = None
    if val_neg:
        nv, kare, dakika, _, _ = yanlis_alarm(val_neg, 0.5, a.n, a.m)
        for e in esikler:
            if yanlis_alarm(val_neg, e, a.n, a.m)[4] / dakika <= 1.0:
                e_ya = float(e)
                break
        if e_ya is not None:
            r, p, _ = pr(val_dr, e_ya)
            yaz(f"[Doğrulama] YA eşiği {e_ya:.2f}: drone'suz {nv} video, {dakika:.1f} dk'da ≤ 1 alarm/dk; "
                f"o eşikte duyarlılık {100 * r:.1f} %")
        else:
            yaz("[Doğrulama] YA eşiği: 0,95'e kadar hiçbir eşik ≤ 1 alarm/dk sağlamadı")
    _, test = yukle("test")
    _, fa = yukle("fa_test")
    esikler_rapor = [(a.esik, "elle")] if a.esik is not None else \
        [(e_f1, "F1, doğrulama")] + ([(e_ya, "yanlış alarm sınırlı, doğrulama")] if e_ya is not None else [])
    dut = yukle("dut_test")[1] if os.path.exists(os.path.join(ONBELLEK, "tahmin_dut_test.json")) else None
    dut_b = None
    liste = os.path.join(VERI, "dut_test_bagimsiz.txt")
    if dut and os.path.exists(liste):
        adlar = {os.path.basename(y)[:-4] for y in open(liste, encoding="utf-8").read().split("\n") if y}
        dut_b = [x for x in dut if f"{x['kaynak']}__{x['video']}__{x['kare']:06d}" in adlar]
    for e, ad in esikler_rapor:
        rapor(yaz, ad, e, test, fa, a.n, a.m)
        if dut:
            rapor_dut(yaz, e, dut)
            if dut_b:
                yaz("[DUT test, eğitimle en az örtüşen alt küme] (en yakın eğitim/doğrulama resmine ortalama piksel "
                    "farkı ≥ 20; tüm DUT testinin ~%65'i eğitimdeki bir resmin neredeyse aynısı)")
                rapor_dut(yaz, e, dut_b)
    yaz("\nPG-07: duyarlılık ≥ 95 %, yanlış alarm ≤ 1/dk")
    with open(os.path.join(ONBELLEK, "sonuc.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(cikti) + "\n")


def main():
    global ONBELLEK, VERI
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    alt = ap.add_subparsers(dest="is_", required=True)
    t = alt.add_parser("tahmin")
    t.add_argument("--agirlik", required=True)
    t.add_argument("--imgsz", type=int, default=640)
    t.add_argument("--sinir", type=int, default=0, help="her kaynaktan ilk N video (sınama)")
    n = alt.add_parser("analiz")
    n.add_argument("--esik", type=float, help="elle güven eşiği (verilmezse F1 ve YA eşikleri)")
    n.add_argument("--n", type=int, default=5)
    n.add_argument("--m", type=int, default=3)
    for p in (t, n):
        p.add_argument("--klasor", default=ONBELLEK, help="önbellek ve sonuç klasörü")
        p.add_argument("--veri", default="yolo", help="veri klasörü adı (yolo, yolo_v2, yolo_v3)")
    a = ap.parse_args()
    ONBELLEK = a.klasor
    VERI = os.path.join(KOK, a.veri)
    tahmin(a) if a.is_ == "tahmin" else analiz(a)


if __name__ == "__main__":
    main()
