"""
Pan ekseni referans simulasyonu (Simulink modelinin birebir Python esi).
Simulink sonuclarini capraz kontrol etmek icin. Ayni denklemler, ayni hizlar:
  sabit adim 1/60000 s (RK4), ic dongu 1 kHz, dis dongu 60 Hz.
"""
import numpy as np
from numba import njit

DEG = np.pi / 180.0


def default_params(JL=2.2e-3):
    P = dict(
        N=3.0, Nr=50.0, Jm=3.4e-6, JL=JL, JL_ref=2.2e-3, f_ref=32.0,
        Tpk=0.215,            # 28 N.cm @1.3 A (iki faz) -> 1.0 A rms mikroadimda tepe tork
        zeta_b=0.03, bm=5e-5, bL=1e-4, Tc=0.005, w_eps=0.01,
        usteps=16,
        Ts_in=1e-3, Ts_out=1 / 60, h=1 / 60000,
        enc_delay=2.2e-3, enc_sigma=0.02 * DEG, enc_bits=12,
        cam_sigma=0.5 * 70.0 / 1280 * DEG,   # 0,5 px varsayim
        tau_d=0.038, tau_pred=0.038,
        alpha=0.5, gate=np.inf,
        Kp=15.0, Kv=60.0, vmax=200 * DEG, amax=2000 * DEG, jmax=50000 * DEG,
        ff=1.0, interp=0.0, tau_c=0.2, tau_f=0.0,
        ramp_rate=72 * DEG, step_amp=0.0, t0=0.2, Tend=2.0, seed=1,
    )
    # kayis burulma rijitligi: spesifikasyondaki formul (motor kilitli varsayimi)
    P['ktheta'] = P['JL_ref'] * (2 * np.pi * P['f_ref']) ** 2
    P['ctheta'] = 2 * P['zeta_b'] * np.sqrt(P['ktheta'] * P['JL_ref'])
    return P


@njit(cache=True)
def acc(x, thc, N, Nr, Jm, JL, Tpk, kth, cth, bm, bL, Tc, weps):
    thm, wm, thL, wL = x[0], x[1], x[2], x[3]
    Tem = Tpk * np.sin(Nr * (thc - thm))
    Tb = kth * (thm / N - thL) + cth * (wm / N - wL)
    am = (Tem - bm * wm - Tb / N) / Jm
    aL = (Tb - bL * wL - Tc * np.tanh(wL / weps)) / JL
    return np.array([wm, am, wL, aL])


@njit(cache=True)
def run(p, nsteps, enc_noise, cam_noise):
    (N, Nr, Jm, JL, Tpk, kth, cth, bm, bL, Tc, weps, qmu, h,
     n_in, n_out, n_encd, n_d, qenc, alpha, gate, tau_pred, Ts_out,
     Kp, Kv, vmax, amax, jmax, ff, interp, Kc, ramp, stepa, t0, Ts_in, tau_f) = p
    ef = 0.0
    x = np.zeros(4)
    ths = 0.0            # adim pozisyonu (cikis ekseni, surekli integral)
    vstep = 0.0
    # ic dongu durumlari
    pp = 0.0; vp = 0.0; ap = 0.0; prev_cmd = 0.0; t_upd = 0.0
    phist = np.zeros(8)
    # dis dongu durumlari
    ps = 0.0; ws = 0.0; init = False
    beta = alpha * alpha / (2 - alpha)
    # gecikme tamponlari
    Lbuf = np.zeros(n_encd + 1)       # enkoder gecikmesi (h adim)
    cmd_q = np.zeros(n_d + 1); w_q = np.zeros(n_d + 1)
    cmd_d = 0.0; w_d = 0.0
    nlog = nsteps // 60 + 1
    log = np.zeros((nlog, 9))
    ie = 0; ic = 0; li = 0
    cmd_now = 0.0; w_now = 0.0
    enc_val = 0.0
    for k in range(nsteps):
        t = k * h
        tgt = ramp * max(t - t0, 0.0) + (stepa if t >= t0 else 0.0)
        # enkoder: gecikmeli + gurultu + 12 bit
        Lbuf[k % (n_encd + 1)] = x[2]
        thL_del = Lbuf[(k + 1) % (n_encd + 1)] if k >= n_encd else 0.0
        # gecikme tamponu (komut, tau_d)
        cmd_q[k % (n_d + 1)] = cmd_now; w_q[k % (n_d + 1)] = w_now
        if k >= n_d:
            cmd_d = cmd_q[(k + 1) % (n_d + 1)]; w_d = w_q[(k + 1) % (n_d + 1)]
        if k % n_in == 0:
            enc_val = np.round((thL_del + enc_noise[ie]) / qenc) * qenc
            ie += 1
        # ---- dis dongu 60 Hz ----
        if k % n_out == 0:
            z = enc_val + (tgt - x[2]) + cam_noise[ic]
            ic += 1
            if not init:
                ps = z; ws = 0.0; init = True
            else:
                pr = ps + ws * Ts_out
                r = z - pr
                if abs(r) > gate:
                    ps = z            # kapi: konumu yeniden yakala, hizi koru
                else:
                    ps = pr + alpha * r
                    ws = ws + beta / Ts_out * r
            cmd_now = ps + ws * tau_pred
            w_now = ws
        # ---- ic dongu 1 kHz ----
        if k % n_in == 0:
            if cmd_d != prev_cmd:
                prev_cmd = cmd_d; t_upd = t
            target = cmd_d + interp * w_d * (t - t_upd)
            vdes = ff * w_d + Kp * (target - pp)
            vdes = min(max(vdes, -vmax), vmax)
            ades = Kv * (vdes - vp)
            ades = min(max(ades, -amax), amax)
            da = ades - ap
            da = min(max(da, -jmax * Ts_in), jmax * Ts_in)
            ap += da; vp += ap * Ts_in; pp += vp * Ts_in
            # enkoder gecikmesi kadar geciktirilmis profil ile kiyas
            for j in range(7, 0, -1):
                phist[j] = phist[j - 1]
            phist[0] = pp
            nd = int(round(0.0022 / Ts_in))
            eraw = phist[nd] - enc_val
            if tau_f > 0:
                ef += Ts_in / (tau_f + Ts_in) * (eraw - ef)   # 1. derece AGF (geri Euler)
            else:
                ef = eraw
            vstep = vp + Kc * ef
        # adim uretimi: surekli integral + mikroadim nicemleme (motor mili)
        thc = np.round(N * ths / qmu) * qmu
        # RK4
        args = (N, Nr, Jm, JL, Tpk, kth, cth, bm, bL, Tc, weps)
        k1 = acc(x, thc, *args)
        k2 = acc(x + 0.5 * h * k1, thc, *args)
        k3 = acc(x + 0.5 * h * k2, thc, *args)
        k4 = acc(x + h * k3, thc, *args)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        ths += vstep * h
        if k % 60 == 0 and li < nlog:
            log[li, 0] = t; log[li, 1] = tgt; log[li, 2] = x[2]
            log[li, 3] = x[0]; log[li, 4] = thc; log[li, 5] = cmd_d
            log[li, 6] = w_d; log[li, 7] = enc_val; log[li, 8] = pp
            li += 1
    return log


def simulate(P):
    h = P['h']
    nsteps = int(round(P['Tend'] / h))
    rng = np.random.default_rng(P['seed'])
    enc_noise = rng.normal(0, P['enc_sigma'], nsteps // 60 + 10)
    cam_noise = rng.normal(0, P['cam_sigma'], nsteps // 1000 + 10)
    qmu = 2 * np.pi / (200 * P['usteps'])
    p = (P['N'], P['Nr'], P['Jm'], P['JL'], P['Tpk'], P['ktheta'], P['ctheta'],
         P['bm'], P['bL'], P['Tc'], P['w_eps'], qmu, h,
         int(round(P['Ts_in'] / h)), int(round(P['Ts_out'] / h)),
         int(round(P['enc_delay'] / h)), int(round(P['tau_d'] / h)),
         2 * np.pi / 2 ** P['enc_bits'], P['alpha'], P['gate'], P['tau_pred'],
         P['Ts_out'], P['Kp'], P['Kv'], P['vmax'], P['amax'], P['jmax'],
         P['ff'], P['interp'], 1.0 / P['tau_c'], P['ramp_rate'], P['step_amp'],
         P['t0'], P['Ts_in'], P['tau_f'])
    log = run(p, nsteps, enc_noise, cam_noise)
    names = ['t', 'tgt', 'thL', 'thm', 'thc', 'cmd', 'w', 'enc', 'prof']
    return {n: log[:, i] for i, n in enumerate(names)}


def modes(P):
    """Dogrusallastirilmis iki kutle + manyetik yay modlari (Hz)."""
    km = P['Tpk'] * P['Nr']
    k, N = P['ktheta'], P['N']
    M = np.diag([P['Jm'], P['JL']])
    K = np.array([[km + k / N**2, -k / N], [-k / N, k]])
    w2 = np.linalg.eigvals(np.linalg.solve(M, K))
    return np.sort(np.sqrt(np.real(w2))) / (2 * np.pi)


def metrics(r, P, settle=0.5):
    e = (r['tgt'] - r['thL']) / DEG
    m = r['t'] > P['t0'] + settle
    px = 70.0 / 1280
    slip = (r['thc'] - r['thm']) * P['Nr'] / (2 * np.pi)   # elektriksel tur
    return dict(rms_deg=np.sqrt(np.mean(e[m] ** 2)), peak_deg=np.max(np.abs(e[r['t'] > P['t0']])),
                rms_px=np.sqrt(np.mean(e[m] ** 2)) / px, mean_deg=np.mean(e[m]),
                max_load_angle_e=np.max(np.abs(slip)))
