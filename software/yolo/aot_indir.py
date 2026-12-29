"""AOT (Airborne Object Tracking) veri setinden seçilen uçuşların PNG karelerini indirir.

Kullanım: python aot_indir.py <secilen_ucuslar.csv> <hedef_klasor>
- Kova herkese açık (hesapsız): airborne-obj-detection-challenge-training, part1.
- Yarıda kalırsa yeniden çalıştır: boyutu tutan dosyalar atlanır.
"""
import concurrent.futures as cf
import csv
import os
import re
import sys
import urllib.parse
import urllib.request

KOVA = "https://airborne-obj-detection-challenge-training.s3.amazonaws.com"
PARCA = "part1"


def listele(onek):
    anahtarlar, devam = [], None
    while True:
        q = {"list-type": "2", "prefix": onek}
        if devam:
            q["continuation-token"] = devam
        t = urllib.request.urlopen(f"{KOVA}/?{urllib.parse.urlencode(q)}", timeout=60).read().decode()
        anahtarlar += list(zip(re.findall(r"<Key>([^<]*)</Key>", t), map(int, re.findall(r"<Size>(\d+)</Size>", t))))
        m = re.search(r"<NextContinuationToken>([^<]*)</NextContinuationToken>", t)
        if not m:
            return anahtarlar
        devam = m.group(1)


def indir(anahtar, boyut, hedef):
    yol = os.path.join(hedef, *anahtar.split("/")[2:])  # <ucus>/<kare>.png
    if os.path.exists(yol) and os.path.getsize(yol) == boyut:
        return 0
    os.makedirs(os.path.dirname(yol), exist_ok=True)
    for deneme in range(5):
        try:
            veri = urllib.request.urlopen(f"{KOVA}/{anahtar}", timeout=120).read()
            if len(veri) != boyut:
                raise IOError("eksik indi")
            with open(yol + ".part", "wb") as f:
                f.write(veri)
            os.replace(yol + ".part", yol)
            return boyut
        except Exception as e:  # ağ hatasında tekrar dene
            hata = e
    raise RuntimeError(f"{anahtar}: {hata}")


def main():
    secim, hedef = sys.argv[1], sys.argv[2]
    ucuslar = [r["flight_id"] for r in csv.DictReader(open(secim, encoding="utf-8"))]
    for i, u in enumerate(ucuslar, 1):
        dosyalar = listele(f"{PARCA}/Images/{u}/")
        toplam = sum(b for _, b in dosyalar)
        with cf.ThreadPoolExecutor(8) as ex:
            list(ex.map(lambda kb: indir(kb[0], kb[1], hedef), dosyalar))
        print(f"{i}/{len(ucuslar)} {u}: {len(dosyalar)} kare, {toplam / 1e9:.2f} GB", flush=True)
    print("BITTI")


if __name__ == "__main__":
    main()
