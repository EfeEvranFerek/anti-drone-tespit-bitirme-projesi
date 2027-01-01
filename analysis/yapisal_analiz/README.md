# Gimbalin yapısal analizi (statik ve modal)

| Klasör | İçerik |
| --- | --- |
| `solidworks/` | SolidWorks Simulation modeli ve çalışma tanımları |
| `matlab/` | Aynı ağı okuyan modal çözücü ve sonuçları |
| `sekiller/` | Ağ, statik sonuç ve ilk iki mod şekli |

## Sonuçlar

| Çalışma | Sonuç |
| --- | --- |
| Yerçekimi (`C_G_4`) | En büyük yer değiştirme 0,0173 mm |
| Kayış yükü (`C_kayis_4`) | En büyük yer değiştirme 0,2935 mm |
| Modal (MATLAB) | 41,2 / 43,7 / 85,6 / 88,8 Hz |

## Çalıştırma

- MATLAB: `matlab/calistir.m` dosyasını çalıştırın. Ağ verisini `veri/C_G_4.zip` içinden kendisi açar. Çıktı `sonuc_modal.txt` ile karşılaştırılabilir.
- `matlab/kiris.m`, çözücüyü analitik ankastre kiriş sonucuyla karşılaştırır (`sonuc_kiris_testi.txt`).
- SolidWorks: sonuç dosyaları (CWR) boyutları nedeniyle depoda yoktur; çalışmalar yeniden çözülünce oluşur.