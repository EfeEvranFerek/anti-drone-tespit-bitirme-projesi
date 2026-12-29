"""Ana analizi ve duyarlılık koşularını depodaki kayıtlarla yeniden üretir -> sonuclar/

  python calistir_hepsi.py      (~1 dk)
"""
import shutil
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
import analiz as A

BURASI = Path(__file__).resolve().parent
KAYIT = BURASI.parent
ORTAK = [str(KAYIT), "--nokta-tablosu", str(KAYIT / "nokta_tablosu_9.csv"),
         "--lazer-tekrar", "1.00:P12=2,0.25:P11=2"]      # bu iki noktanın lazeri ikinci yerleştirmeye ait
KOSULAR = {                                              # ad: (ek seçenekler)
    "ana": [],                                                       # σ_ref: P1'in dört tekrarı
    "duyarlilik_birlesik": ["--sigma-ref", "0.00740", "--n-ref", "9"],   # P1 + B = 1 m kontrol tekrarları
    "duyarlilik_ilk_haric": ["--sref-tekrarlar", "2,3,4"],               # P1'in ilk tekrarı hariç
    "duyarlilik_3mm": ["--sigma-ref", "0.003", "--n-ref", "10"],         # protokol varsayımı
    "duyarlilik_govde82": ["--govde-mm", "82"],                          # önden ölçülen dört noktada 82 mm
}
ANA_DOSYALAR = ["nokta_tablosu.csv", "karar_tablosu.csv", "grafik1_hata_mesafe.png", "grafik2_ni.png",
                "grafik3_kalibrasyon_teshisi.png"]

hedef = BURASI / "sonuclar"
hedef.mkdir(exist_ok=True)
for ad, ek in KOSULAR.items():
    with tempfile.TemporaryDirectory() as t:
        r = A.analiz(A.argumanlar(ORTAK + ek + ["--cikti", t]))
        shutil.copy(Path(t, "ozet.txt"), hedef / f"ozet_{ad}.txt")
        if ad == "ana":
            for f in ANA_DOSYALAR:
                shutil.copy(Path(t, f), hedef / f)
        bant = r["bant"]
        print(f"{ad:22s} RMS(n_i) = {r['rms_ni']:.3f}  bant [{bant[0]:.3f}; {bant[1]:.3f}]  "
              f"{'GEÇTİ' if r['gecti'] else 'KALDI'}")
