"""Güncel gimbal gövdesinin eksen ataletleri (1 Ocak 2027 kütle tablosu, vidalar dahil).

`BEYSTAR_GOVDE=guncel` ortam değişkeniyle `gimbal_takip.py` bu ataletleri kullanır, sonuçlar
`kayitlar/guncel_govde/` klasörüne yazılır. Yalnız eksen ataletleri değişir; parçaların görünüşü, kameranın yeri
ve gövdenin rijitliği ön tasarımdaki gibi kalır.
"""
import mujoco
import numpy as np

PAN, TILT = 2.98e-4, 2.11e-5      # kg·m² (ön tasarım modelinde 2,80e-3 ve 2,69e-5)


def _kutle_matrisi(m):
    d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    o = np.zeros((m.nv, m.nv))
    for i in range(m.nv):
        e, r = np.zeros(m.nv), np.zeros(m.nv)
        e[i] = 1; mujoco.mj_mulM(m, d, r, e); o[:, i] = r
    return o


def uygula(m):
    for a in ("ist1", "ist2"):
        jp, jt = m.joint(a + "_pan").id, m.joint(a + "_tilt").id
        bp, bt = int(m.jnt_bodyid[jp]), int(m.jnt_bodyid[jt])
        ip, it = m.jnt_dofadr[jp], m.jnt_dofadr[jt]
        k = TILT / _kutle_matrisi(m)[it, it]
        m.body_mass[bt] *= k; m.body_inertia[bt] *= k
        m.body_ipos[bp][:2] = 0; m.body_iquat[bp] = [1, 0, 0, 0]; m.body_inertia[bp] = 1e-4
        m.body_inertia[bp][2] += PAN - _kutle_matrisi(m)[ip, ip]
        m.body_inertia[bp][:2] = m.body_inertia[bp][2]
        mujoco.mj_setConst(m, mujoco.MjData(m))
        o = _kutle_matrisi(m)
        assert abs(o[ip, ip] / PAN - 1) < 1e-3 and abs(o[it, it] / TILT - 1) < 1e-3
