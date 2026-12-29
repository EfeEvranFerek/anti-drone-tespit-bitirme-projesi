"""Kablolar (spatial tendon) bir cismin içinden geçiyor mu? Her kablo parçası boyunca ışın atılır.

Parçanın iki ucundan 4 mm içeride kalan bir çarpma = kablo o cismin içinden geçiyor. Uçlardaki temas
(kablonun bağlandığı yüzey) ve kablo bağları (kabloyu bilerek sarar) sayılmaz. Gimbal birkaç pan/tilt açısında denenir.

Çalıştırma:  python kablo_kontrol.py
"""
import math
from pathlib import Path

import mujoco
import numpy as np

KLASOR = Path(__file__).parent
PAY = 0.004


def kontrol(model, data):
    sorunlar = []
    gid = np.zeros(1, np.int32)
    for t in range(model.ntendon):
        adr, n = model.tendon_adr[t], model.tendon_num[t]
        noktalar = [data.site_xpos[model.wrap_objid[adr + i]].copy() for i in range(n)]
        for a, b in zip(noktalar[:-1], noktalar[1:]):
            v = b - a; L = np.linalg.norm(v)
            if L < 2 * PAY:
                continue
            d = mujoco.mj_ray(model, data, a + v / L * PAY, v / L, None, 1, -1, gid)
            if 0 <= d < L - 2 * PAY and "kablo_bagi" not in model.geom(gid[0]).name:   # bağ kabloyu bilerek sarar
                sorunlar.append((model.tendon(t).name, model.geom(gid[0]).name, round(d * 1000)))
    return sorunlar


if __name__ == "__main__":
    model = mujoco.MjModel.from_xml_path(str(KLASOR / "sahne.xml"))
    data = mujoco.MjData(model)
    hepsi = {}
    for pan, tilt in ((25, -8), (-30, 5), (45, -20)):
        data.qpos[:] = model.qpos0
        for ad in ("ist1", "ist2"):
            data.qpos[model.joint(f"{ad}_pan").qposadr[0]] = math.radians(pan)
            data.qpos[model.joint(f"{ad}_tilt").qposadr[0]] = math.radians(tilt)
        mujoco.mj_forward(model, data)
        for s in kontrol(model, data):
            hepsi.setdefault(s[:2], []).append((pan, tilt, s[2]))
    print(f"cismin içinden geçen kablo parçası: {len(hepsi)}")
    for (kablo, geom), r in sorted(hepsi.items()):
        print(f"  {kablo:24s} → {geom:28s} açılar {[x[:2] for x in r]}")
