# İki kameralı ölçüm yazılımı

Berkay Dal. İki Logitech C270 ile kalibrasyon ve üçgenleme.

| Dosya | İş |
| --- | --- |
| `c270_on_test.py` | Kameranın pozlama ve zamanlama testi |
| `satranc_tahtasi.py` | Kalibrasyon tahtası çıktısı |
| `kamera.py` | İki kamerayı açar, kare çifti kaydeder |
| `kalibrasyon.py` | İç ve stereo kalibrasyon |
| `olcum.py` | Tenis topunu renginden bulur, üçgenler, kaydeder |
| `denetle.py` | Ölçüm kayıtlarını denetler |
| `yolo_dene.py` | Hazır modelle canlı deneme |

Kullanım her dosyanın başında yazar. Gerekenler: `opencv-python numpy`; `yolo_dene.py` için `ultralytics`.
