"""Gimbal bütün açılarda dönerken parçalar birbirine çarpıyor mu? (geometri payı kontrolü)

Pan 0–360°, tilt −60…+80° taranır. Bilerek iç içe olan çiftler (mil–rulman, göbek–mil, kayış–kasnak)
yok sayılır; açıyla değişmeyen temaslar da (sıfır açıda zaten var olanlar) ayrıca bildirilir.
"""
from pathlib import Path

import mujoco
import numpy as np

KLASOR = Path(__file__).parent
xml = (KLASOR / "istasyon.xml").read_text(encoding="utf-8")
xml = xml.replace('<default><geom contype="0" conaffinity="0"/></default>',
                  '<default><geom contype="1" conaffinity="1"/></default>')
xml = xml.replace('<option timestep', '<option><flag filterparent="disable"/></option>\n  <option timestep')
model = mujoco.MjModel.from_xml_string(xml)
data = mujoco.MjData(model)

BILEREK = ("mil", "rulman", "miknatis", "kelepce", "kel_", "gobek", "k60", "k20", "kayis", "zemin",
           "ayak", "vida", "kart", "cip", "kamera", "lens", "besik")


def temaslar(pan, tilt, esik=0.5e-3):
    data.qpos[:] = 0
    data.qpos[model.joint("ist1_pan").qposadr[0]] = np.radians(pan)
    data.qpos[model.joint("ist1_tilt").qposadr[0]] = np.radians(tilt)
    mujoco.mj_forward(model, data)
    out = set()
    for c in data.contact[:data.ncon]:
        a, b = model.geom(c.geom1).name, model.geom(c.geom2).name
        ba, bb = model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]
        if ba == bb or c.dist > -esik:
            continue
        if any(k in a for k in BILEREK) and any(k in b for k in BILEREK):
            continue
        # yalnızca farklı hareket gövdeleri arasındaki temaslar ilginç
        out.add(tuple(sorted((a, b))))
    return out


taban = temaslar(0, 0)
yeni = {}
for pan in range(0, 360, 5):
    for tilt in range(-60, 81, 10):
        for cift in temaslar(pan, tilt) - taban:
            yeni.setdefault(cift, []).append((pan, tilt))

print("sıfır açıda var olan (sabit) temaslar:", len(taban))
for c in sorted(taban):
    print("  ", c)
print("dönerken ortaya çıkan çarpışmalar:", len(yeni))
for c, acilar in sorted(yeni.items()):
    print("  ", c, f"{len(acilar)} açıda, ör. pan/tilt {acilar[0]}")
